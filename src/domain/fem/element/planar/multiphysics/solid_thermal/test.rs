use crate::{
    constitutive::{
        multiphysics::{Canonical, SolidThermal},
        solid::{
            PlaneStrain,
            thermoelastic::{
                Thermoelastic,
                test::{
                    BULK_MODULUS, COEFFICIENT_OF_THERMAL_EXPANSION,
                    COEFFICIENT_OF_THERMAL_EXPANSION_SLOPE, REFERENCE_TEMPERATURE, SHEAR_MODULUS,
                },
            },
            thermohyperelastic::NeoHookean,
        },
        thermal::conduction::{Fourier, test::THERMAL_CONDUCTIVITY},
    },
    fem::element::{
        multiphysics::solid_thermal::thermoelastic_thermal_conduction::{
            rates::ThermoelasticThermalConductionRateFiniteElement,
            steady::ThermoelasticThermalConductionFiniteElement,
        },
        planar::{
            PlanarElementNodalCoordinates, PlanarElementNodalVelocities,
            test::{quadrilateral, triangle},
        },
        thermal::ElementNodalTemperatures,
    },
    math::{
        EPSILON, Scalar,
        assert::{Assert, AssertionError, perturbation},
    },
    units::{Length, Temperature, Velocity},
};
use core::array::from_fn;

type Model = Canonical<PlaneStrain<NeoHookean>, Fourier>;

/// An element in the plane with both the steady and the rate thermoelastic conduction.
trait Planar<const G: usize, const N: usize>:
    ThermoelasticThermalConductionFiniteElement<Model, G, 2, N, N>
    + ThermoelasticThermalConductionRateFiniteElement<Model, G, 2, N, N>
{
}

impl<T, const G: usize, const N: usize> Planar<G, N> for T where
    T: ThermoelasticThermalConductionFiniteElement<Model, G, 2, N, N>
        + ThermoelasticThermalConductionRateFiniteElement<Model, G, 2, N, N>
{
}

const TRIANGLE: [[Scalar; 2]; 3] = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]];
const QUADRILATERAL: [[Scalar; 2]; 4] = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];

fn model() -> Model {
    (
        PlaneStrain(NeoHookean {
            bulk_modulus: BULK_MODULUS,
            shear_modulus: SHEAR_MODULUS,
            coefficient_of_thermal_expansion: COEFFICIENT_OF_THERMAL_EXPANSION,
            coefficient_of_thermal_expansion_slope: COEFFICIENT_OF_THERMAL_EXPANSION_SLOPE,
            reference_temperature: REFERENCE_TEMPERATURE,
        }),
        Fourier {
            thermal_conductivity: THERMAL_CONDUCTIVITY,
        },
    )
        .into()
}

fn deformed<const N: usize>(reference: [[Scalar; 2]; N]) -> PlanarElementNodalCoordinates<N> {
    reference
        .map(|[a, b]| {
            [
                1.1 * a + 0.2 * b + 0.03 * (3.0 * b).sin(),
                -0.1 * a + 0.9 * b + 0.03 * (2.0 * a).cos(),
            ]
        })
        .into()
}

fn temperatures<const N: usize>() -> ElementNodalTemperatures<N> {
    (0..N)
        .map(|node| Temperature::kelvin(100.1 + 0.3 * node as f64))
        .collect()
}

fn velocities<const N: usize>() -> PlanarElementNodalVelocities<N> {
    from_fn(|node| [0.1 + 0.03 * node as f64, -0.2 + 0.05 * node as f64]).into()
}

fn at_rest<const N: usize>() -> PlanarElementNodalVelocities<N> {
    from_fn(|_| [0.0; 2]).into()
}

fn steady_forces<E, const G: usize, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    nodal_temperatures: &ElementNodalTemperatures<N>,
) -> crate::fem::element::multiphysics::solid_thermal::ElementNodalForcesSolidThermal<N, 2>
where
    E: Planar<G, N>,
{
    ThermoelasticThermalConductionFiniteElement::nodal_forces(
        element,
        &model(),
        coordinates,
        nodal_temperatures,
    )
    .unwrap()
}

fn rate_forces<E, const G: usize, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    nodal_velocities: &PlanarElementNodalVelocities<N>,
    nodal_temperatures: &ElementNodalTemperatures<N>,
) -> crate::fem::element::multiphysics::solid_thermal::ElementNodalForcesSolidThermal<N, 2>
where
    E: Planar<G, N>,
{
    ThermoelasticThermalConductionRateFiniteElement::nodal_forces(
        element,
        &model(),
        coordinates,
        nodal_velocities,
        nodal_temperatures,
    )
    .unwrap()
}

fn the_solid_stiffness_is_the_derivative_of_the_solid_force<E, const G: usize, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let (solid, _, _) = ThermoelasticThermalConductionFiniteElement::nodal_stiffnesses(
        element,
        &model(),
        coordinates,
        &temperatures(),
    )
    .unwrap();
    (0..N).try_for_each(|node_b| {
        (0..2).try_for_each(|k| {
            let forces = |step: Scalar| {
                let mut coordinates = coordinates.clone();
                coordinates[node_b][k] += perturbation::<Length>(step);
                steady_forces(element, &coordinates, &temperatures())
            };
            let (forward, backward) = (forces(0.5 * EPSILON), forces(-0.5 * EPSILON));
            (0..N).try_for_each(|node_a| {
                (0..2).try_for_each(|i| {
                    Assert::default().eq_within_fd_tol(
                        (forward[node_a].0[i] - backward[node_a].0[i])
                            / perturbation::<Length>(EPSILON),
                        &solid[node_a][node_b][i][k],
                    )
                })
            })
        })
    })
}

fn the_coupling_is_the_derivative_of_the_solid_force_in_temperature<
    E,
    const G: usize,
    const N: usize,
>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let (_, coupling, _) = ThermoelasticThermalConductionFiniteElement::nodal_stiffnesses(
        element,
        &model(),
        coordinates,
        &temperatures(),
    )
    .unwrap();
    assert!((0..N).any(|a| (0..N).any(|b| (0..2).any(|i| coupling[a][b][i].value() != 0.0))));
    (0..N).try_for_each(|node_b| {
        let forces = |step: Scalar| {
            let mut nodal_temperatures = temperatures();
            nodal_temperatures[node_b] += perturbation::<Temperature>(step);
            steady_forces(element, coordinates, &nodal_temperatures)
        };
        let (forward, backward) = (forces(0.5 * EPSILON), forces(-0.5 * EPSILON));
        (0..N).try_for_each(|node_a| {
            (0..2).try_for_each(|i| {
                Assert::default().eq_within_fd_tol(
                    (forward[node_a].0[i] - backward[node_a].0[i])
                        / perturbation::<Temperature>(EPSILON),
                    &coupling[node_a][node_b][i],
                )
            })
        })
    })
}

fn the_thermal_stiffness_is_the_derivative_of_the_heat_force<E, const G: usize, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let (_, _, thermal) = ThermoelasticThermalConductionFiniteElement::nodal_stiffnesses(
        element,
        &model(),
        coordinates,
        &temperatures(),
    )
    .unwrap();
    (0..N).try_for_each(|node_b| {
        let forces = |step: Scalar| {
            let mut nodal_temperatures = temperatures();
            nodal_temperatures[node_b] += perturbation::<Temperature>(step);
            steady_forces(element, coordinates, &nodal_temperatures)
        };
        let (forward, backward) = (forces(0.5 * EPSILON), forces(-0.5 * EPSILON));
        (0..N).try_for_each(|node_a| {
            Assert::default().eq_within_fd_tol(
                (forward[node_a].1 - backward[node_a].1) / perturbation::<Temperature>(EPSILON),
                &thermal[node_a][node_b],
            )
        })
    })
}

fn the_forces_balance<E, const G: usize, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let forces = rate_forces(element, coordinates, &velocities(), &temperatures());
    let scale = (0..N)
        .map(|node| forces[node].0[0].value().abs())
        .fold(0.0, f64::max);
    assert!(scale > 1e-6);
    (0..2).for_each(|i| {
        let sum = (0..N).map(|node| forces[node].0[i].value()).sum::<f64>();
        assert!(sum.abs() < 1e-9 * scale, "{sum} against {scale}")
    });
    // Only conduction, which moves heat from node to node, leaves the heat force balanced.
    let steady = steady_forces(element, coordinates, &temperatures());
    let heat = (0..N).map(|node| steady[node].1.value()).sum::<f64>();
    assert!(heat.abs() < 1e-9 * scale, "{heat} against {scale}");
    Ok(())
}

fn at_rest_the_rate_forces_are_the_steady_forces<E, const G: usize, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let steady = steady_forces(element, coordinates, &temperatures());
    let transient = rate_forces(element, coordinates, &at_rest(), &temperatures());
    (0..N).try_for_each(|node| {
        (0..2).try_for_each(|i| {
            Assert::default().eq_within_tols(transient[node].0[i], &steady[node].0[i])
        })?;
        Assert::default().eq_within_tols(transient[node].1, &steady[node].1)
    })
}

fn the_heating_stiffnesses_are_the_derivatives_of_the_heat_force<
    E,
    const G: usize,
    const N: usize,
>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let (_, heating_stiffnesses, heatings) =
        ThermoelasticThermalConductionRateFiniteElement::nodal_stiffnesses(
            element,
            &model(),
            coordinates,
            &velocities(),
            &temperatures(),
        )
        .unwrap();
    assert!((0..N).any(|a| (0..N).any(|b| (0..2).any(|k| heatings[a][b][k].value() != 0.0))));
    assert!(
        (0..N).any(|a| {
            (0..N).any(|b| (0..2).any(|k| heating_stiffnesses[a][b][k].value() != 0.0))
        })
    );
    (0..N).try_for_each(|node_b| {
        (0..2).try_for_each(|k| {
            let in_velocity = |step: Scalar| {
                let mut nodal_velocities = velocities();
                nodal_velocities[node_b][k] += perturbation::<Velocity>(step);
                rate_forces(element, coordinates, &nodal_velocities, &temperatures())
            };
            let in_coordinate = |step: Scalar| {
                let mut coordinates = coordinates.clone();
                coordinates[node_b][k] += perturbation::<Length>(step);
                rate_forces(element, &coordinates, &velocities(), &temperatures())
            };
            let (v_forward, v_backward) = (in_velocity(0.5 * EPSILON), in_velocity(-0.5 * EPSILON));
            let (x_forward, x_backward) =
                (in_coordinate(0.5 * EPSILON), in_coordinate(-0.5 * EPSILON));
            (0..N).try_for_each(|node_a| {
                Assert::default().eq_within_fd_tol(
                    (v_forward[node_a].1 - v_backward[node_a].1)
                        / perturbation::<Velocity>(EPSILON),
                    &heatings[node_a][node_b][k],
                )?;
                Assert::default().eq_within_fd_tol(
                    (x_forward[node_a].1 - x_backward[node_a].1) / perturbation::<Length>(EPSILON),
                    &heating_stiffnesses[node_a][node_b][k],
                )
            })
        })
    })
}

fn the_thermal_stiffness_in_motion_is_the_derivative_of_the_heat_force<
    E,
    const G: usize,
    const N: usize,
>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: Planar<G, N>,
{
    let ((_, _, thermal), _, _) =
        ThermoelasticThermalConductionRateFiniteElement::nodal_stiffnesses(
            element,
            &model(),
            coordinates,
            &velocities(),
            &temperatures(),
        )
        .unwrap();
    (0..N).try_for_each(|node_b| {
        let forces = |step: Scalar| {
            let mut nodal_temperatures = temperatures();
            nodal_temperatures[node_b] += perturbation::<Temperature>(step);
            rate_forces(element, coordinates, &velocities(), &nodal_temperatures)
        };
        let (forward, backward) = (forces(0.5 * EPSILON), forces(-0.5 * EPSILON));
        (0..N).try_for_each(|node_a| {
            Assert::default().eq_within_fd_tol(
                (forward[node_a].1 - backward[node_a].1) / perturbation::<Temperature>(EPSILON),
                &thermal[node_a][node_b],
            )
        })
    })
}

/// The strain in a triangle is the same everywhere, so that its forces are the stress of the model
/// at the mean temperature, pushed through the gradients of the shape functions by the volume.
#[test]
fn the_solid_forces_of_a_triangle_are_the_stress_of_the_model() -> Result<(), AssertionError> {
    let coordinates = deformed(TRIANGLE);
    let gradients = [[-0.5, -1.0], [0.5, 0.0], [0.0, 1.0]];
    let mut deformation_gradient = [[0.0; 3]; 3];
    deformation_gradient[2][2] = 1.0;
    (0..3).for_each(|node| {
        (0..2).for_each(|i| {
            (0..2).for_each(|j| {
                deformation_gradient[i][j] += coordinates[node][i].value() * gradients[node][j]
            })
        })
    });
    let mean = (0..3)
        .map(|node| temperatures::<3>()[node].value())
        .sum::<Scalar>()
        / 3.0;
    let stress = model()
        .solid_constitutive_model()
        .first_piola_kirchhoff_stress(&deformation_gradient.into(), Temperature::kelvin(mean))
        .unwrap();
    assert!(stress[2][2].value().abs() > 1e-6);
    let forces = steady_forces(&triangle(0.3), &coordinates, &temperatures());
    (0..3).try_for_each(|node| {
        (0..2).try_for_each(|i| {
            Assert::default().eq_within_tols(
                forces[node].0[i].value(),
                &(0.3
                    * (0..2)
                        .map(|j| stress[i][j].value() * gradients[node][j])
                        .sum::<Scalar>()),
            )
        })
    })
}

macro_rules! on_both_elements {
    ($($check: ident),* $(,)?) => {
        mod triangle {
            use super::*;
            $(
                #[test]
                fn $check() -> Result<(), AssertionError> {
                    super::$check(&triangle(0.3), &deformed(TRIANGLE))
                }
            )*
        }
        mod quadrilateral {
            use super::*;
            $(
                #[test]
                fn $check() -> Result<(), AssertionError> {
                    super::$check(&quadrilateral(0.3), &deformed(QUADRILATERAL))
                }
            )*
        }
    };
}

on_both_elements!(
    the_forces_balance,
    the_solid_stiffness_is_the_derivative_of_the_solid_force,
    the_coupling_is_the_derivative_of_the_solid_force_in_temperature,
    the_thermal_stiffness_is_the_derivative_of_the_heat_force,
    at_rest_the_rate_forces_are_the_steady_forces,
    the_heating_stiffnesses_are_the_derivatives_of_the_heat_force,
    the_thermal_stiffness_in_motion_is_the_derivative_of_the_heat_force,
);
