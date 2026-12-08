use super::*;
use crate::{
    fem::element::planar::{Quadrilateral, Triangle},
    math::assert::{Assert, AssertionError},
};

fn triangle(thickness: f64) -> Triangle {
    (
        PlanarElementNodalReferenceCoordinates::<3>::from([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
        Quantity::new(thickness),
    )
        .into()
}

fn quadrilateral(thickness: f64) -> Quadrilateral {
    (
        PlanarElementNodalReferenceCoordinates::<4>::from([
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [0.0, 1.0],
        ]),
        Quantity::new(thickness),
    )
        .into()
}

#[test]
fn the_volume_of_a_triangle_is_its_area_times_its_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(triangle(0.5).volume(), &Quantity::<Volume>::new(0.5))
}

#[test]
fn the_volume_of_a_quadrilateral_is_its_area_times_its_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(quadrilateral(0.25).volume(), &Quantity::<Volume>::new(0.5))
}

#[test]
fn the_volume_is_proportional_to_the_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(triangle(3.0).volume(), &(triangle(1.0).volume() * 3.0))?;
    Assert::default().eq_within_tols(
        quadrilateral(3.0).volume(),
        &(quadrilateral(1.0).volume() * 3.0),
    )
}

#[test]
fn the_gradient_vectors_do_not_depend_on_the_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        triangle(0.01).gradient_vectors(),
        triangle(100.0).gradient_vectors(),
    )?;
    Assert::default().eq_within_tols(
        quadrilateral(0.01).gradient_vectors(),
        quadrilateral(100.0).gradient_vectors(),
    )
}

#[test]
fn the_gradient_vectors_of_a_triangle_are_those_of_its_shape_functions()
-> Result<(), AssertionError> {
    let gradient_vectors = triangle(1.0);
    let found = &gradient_vectors.gradient_vectors()[0];
    [[-0.5, -1.0], [0.5, 0.0], [0.0, 1.0]]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| {
            (0..2).try_for_each(|axis| {
                Assert::default().eq_within_tols(found[node][axis].value(), &expected[axis])
            })
        })
}

mod plane_strain {
    use super::*;
    use crate::{constitutive::solid::hyperelastic::NeoHookean, math::Scalar, units::Stress};

    const STEP: Scalar = 1e-6;

    fn tolerance(value: Scalar) -> Assert {
        Assert {
            abs_tol: value,
            rel_tol: value,
            ..Default::default()
        }
    }

    fn material() -> PlaneStrain<NeoHookean> {
        PlaneStrain(NeoHookean {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        })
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

    fn moved<const N: usize>(
        coordinates: &PlanarElementNodalCoordinates<N>,
        node: usize,
        axis: usize,
        by: Scalar,
    ) -> PlanarElementNodalCoordinates<N> {
        let mut coordinates = coordinates.clone();
        coordinates[node][axis] += Quantity::new(by);
        coordinates
    }

    fn the_forces_sum_to_zero<E, const N: usize>(
        element: &E,
        coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<(), AssertionError>
    where
        E: ElasticItem<
                PlaneStrain<NeoHookean>,
                Coordinates = PlanarElementNodalCoordinates<N>,
                Forces = PlanarElementNodalForcesSolid<N>,
                Error = FiniteElementError,
            >,
    {
        let forces = element.nodal_forces(&material(), coordinates).unwrap();
        (0..2).try_for_each(|i| {
            tolerance(1e-12).eq_within_tols(
                forces.iter().map(|force| force[i].value()).sum::<Scalar>(),
                &0.0,
            )
        })
    }

    fn the_forces_are_the_derivatives_of_the_energy<E, const N: usize>(
        element: &E,
        coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<(), AssertionError>
    where
        E: HyperelasticItem<
                PlaneStrain<NeoHookean>,
                Coordinates = PlanarElementNodalCoordinates<N>,
                Forces = PlanarElementNodalForcesSolid<N>,
                Error = FiniteElementError,
            >,
    {
        let forces = element.nodal_forces(&material(), coordinates).unwrap();
        (0..N).try_for_each(|node| {
            (0..2).try_for_each(|axis| {
                let energy = |by: Scalar| {
                    element
                        .helmholtz_free_energy(&material(), &moved(coordinates, node, axis, by))
                        .unwrap()
                        .value()
                };
                tolerance(1e-6).eq_within_tols(
                    forces[node][axis].value(),
                    &((energy(STEP) - energy(-STEP)) / (2.0 * STEP)),
                )
            })
        })
    }

    fn the_stiffnesses_are_the_derivatives_of_the_forces<E, const N: usize>(
        element: &E,
        coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<(), AssertionError>
    where
        E: ElasticItem<
                PlaneStrain<NeoHookean>,
                Coordinates = PlanarElementNodalCoordinates<N>,
                Forces = PlanarElementNodalForcesSolid<N>,
                Stiffnesses = PlanarElementNodalStiffnessesSolid<N>,
                Error = FiniteElementError,
            >,
    {
        let stiffnesses = element.nodal_stiffnesses(&material(), coordinates).unwrap();
        (0..N).try_for_each(|node_b| {
            (0..2).try_for_each(|axis| {
                let forces = |by: Scalar| {
                    element
                        .nodal_forces(&material(), &moved(coordinates, node_b, axis, by))
                        .unwrap()
                };
                let (plus, minus) = (forces(STEP), forces(-STEP));
                (0..N).try_for_each(|node_a| {
                    (0..2).try_for_each(|i| {
                        tolerance(1e-6).eq_within_tols(
                            stiffnesses[node_a][node_b][i][axis].value(),
                            &((plus[node_a][i].value() - minus[node_a][i].value()) / (2.0 * STEP)),
                        )
                    })
                })
            })
        })
    }

    fn triangle_deformed() -> PlanarElementNodalCoordinates<3> {
        deformed([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    }

    fn quadrilateral_deformed() -> PlanarElementNodalCoordinates<4> {
        deformed([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    }

    #[test]
    fn the_forces_of_a_triangle_sum_to_zero() -> Result<(), AssertionError> {
        the_forces_sum_to_zero(&triangle(0.3), &triangle_deformed())
    }

    #[test]
    fn the_forces_of_a_quadrilateral_sum_to_zero() -> Result<(), AssertionError> {
        the_forces_sum_to_zero(&quadrilateral(0.3), &quadrilateral_deformed())
    }

    #[test]
    fn the_forces_of_a_triangle_are_the_derivatives_of_its_energy() -> Result<(), AssertionError> {
        the_forces_are_the_derivatives_of_the_energy(&triangle(0.3), &triangle_deformed())
    }

    #[test]
    fn the_forces_of_a_quadrilateral_are_the_derivatives_of_its_energy()
    -> Result<(), AssertionError> {
        the_forces_are_the_derivatives_of_the_energy(&quadrilateral(0.3), &quadrilateral_deformed())
    }

    #[test]
    fn the_stiffnesses_of_a_triangle_are_the_derivatives_of_its_forces()
    -> Result<(), AssertionError> {
        the_stiffnesses_are_the_derivatives_of_the_forces(&triangle(0.3), &triangle_deformed())
    }

    #[test]
    fn the_stiffnesses_of_a_quadrilateral_are_the_derivatives_of_its_forces()
    -> Result<(), AssertionError> {
        the_stiffnesses_are_the_derivatives_of_the_forces(
            &quadrilateral(0.3),
            &quadrilateral_deformed(),
        )
    }

    #[test]
    fn the_forces_are_proportional_to_the_thickness() -> Result<(), AssertionError> {
        let coordinates = quadrilateral_deformed();
        let thin = quadrilateral(1.0)
            .nodal_forces(&material(), &coordinates)
            .unwrap();
        let thick = quadrilateral(3.0)
            .nodal_forces(&material(), &coordinates)
            .unwrap();
        Assert::default().eq_within_tols(&thick, &(thin * 3.0))
    }
}
