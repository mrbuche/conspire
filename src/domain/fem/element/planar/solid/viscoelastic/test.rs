use super::*;
use crate::{
    constitutive::{
        canonical::Canonical, fluid::hyperviscous::Newtonian, solid::elastic::AlmansiHamelEulerian,
    },
    fem::element::planar::{PlanarElementNodalReferenceCoordinates, Quadrilateral, Triangle},
    math::{
        Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Stress, Viscosity},
};

const STEP: Scalar = 1e-6;

type Material = PlaneStrain<Canonical<AlmansiHamelEulerian, Newtonian>>;

fn material() -> Material {
    PlaneStrain(Canonical::from((
        AlmansiHamelEulerian {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        },
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    )))
}

fn tolerance(value: Scalar) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

fn triangle(thickness: Scalar) -> Triangle {
    (
        PlanarElementNodalReferenceCoordinates::<3>::from([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
        Quantity::new(thickness),
    )
        .into()
}

fn quadrilateral(thickness: Scalar) -> Quadrilateral {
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

fn velocities<const N: usize>(reference: [[Scalar; 2]; N]) -> PlanarElementNodalVelocities<N> {
    reference
        .map(|[a, b]| [0.3 * a - 0.1 * b + 0.05, 0.2 * b + 0.07 * a - 0.02])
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

fn sped<const N: usize>(
    velocities: &PlanarElementNodalVelocities<N>,
    node: usize,
    axis: usize,
    by: Scalar,
) -> PlanarElementNodalVelocities<N> {
    let mut velocities = velocities.clone();
    velocities[node][axis] += Quantity::new(by);
    velocities
}

fn the_forces_sum_to_zero<E, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    velocities: &PlanarElementNodalVelocities<N>,
) -> Result<(), AssertionError>
where
    E: ViscoelasticItem<
            Material,
            Coordinates = PlanarElementNodalCoordinates<N>,
            Velocities = PlanarElementNodalVelocities<N>,
            Forces = PlanarElementNodalForcesSolid<N>,
            Error = FiniteElementError,
        >,
{
    let forces = element
        .nodal_forces(&material(), coordinates, velocities)
        .unwrap();
    (0..2).try_for_each(|i| {
        tolerance(1e-12).eq_within_tols(
            forces.iter().map(|force| force[i].value()).sum::<Scalar>(),
            &0.0,
        )
    })
}

fn the_stiffnesses_are_the_derivatives_of_the_forces<E, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    velocities: &PlanarElementNodalVelocities<N>,
) -> Result<(), AssertionError>
where
    E: ViscoelasticItem<
            Material,
            Coordinates = PlanarElementNodalCoordinates<N>,
            Velocities = PlanarElementNodalVelocities<N>,
            Forces = PlanarElementNodalForcesSolid<N>,
            Stiffnesses = PlanarElementNodalStiffnessesSolid<N>,
            Error = FiniteElementError,
        >,
{
    let stiffnesses = element
        .nodal_stiffnesses(&material(), coordinates, velocities)
        .unwrap();
    (0..N).try_for_each(|node_b| {
        (0..2).try_for_each(|axis| {
            let forces = |by: Scalar| {
                element
                    .nodal_forces(
                        &material(),
                        &moved(coordinates, node_b, axis, by),
                        velocities,
                    )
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

fn the_dampings_are_the_derivatives_of_the_forces<E, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    velocities: &PlanarElementNodalVelocities<N>,
) -> Result<(), AssertionError>
where
    E: ViscoelasticItem<
            Material,
            Coordinates = PlanarElementNodalCoordinates<N>,
            Velocities = PlanarElementNodalVelocities<N>,
            Forces = PlanarElementNodalForcesSolid<N>,
            Dampings = PlanarElementNodalDampingsSolid<N>,
            Error = FiniteElementError,
        >,
{
    let dampings = element
        .nodal_dampings(&material(), coordinates, velocities)
        .unwrap();
    (0..N).try_for_each(|node_b| {
        (0..2).try_for_each(|axis| {
            let forces = |by: Scalar| {
                element
                    .nodal_forces(
                        &material(),
                        coordinates,
                        &sped(velocities, node_b, axis, by),
                    )
                    .unwrap()
            };
            let (plus, minus) = (forces(STEP), forces(-STEP));
            (0..N).try_for_each(|node_a| {
                (0..2).try_for_each(|i| {
                    tolerance(1e-6).eq_within_tols(
                        dampings[node_a][node_b][i][axis].value(),
                        &((plus[node_a][i].value() - minus[node_a][i].value()) / (2.0 * STEP)),
                    )
                })
            })
        })
    })
}

const TRIANGLE: [[Scalar; 2]; 3] = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]];
const QUADRILATERAL: [[Scalar; 2]; 4] = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];

#[test]
fn the_forces_of_a_triangle_sum_to_zero() -> Result<(), AssertionError> {
    the_forces_sum_to_zero(&triangle(0.3), &deformed(TRIANGLE), &velocities(TRIANGLE))
}

#[test]
fn the_forces_of_a_quadrilateral_sum_to_zero() -> Result<(), AssertionError> {
    the_forces_sum_to_zero(
        &quadrilateral(0.3),
        &deformed(QUADRILATERAL),
        &velocities(QUADRILATERAL),
    )
}

#[test]
fn the_stiffnesses_of_a_triangle_are_the_derivatives_of_its_forces() -> Result<(), AssertionError> {
    the_stiffnesses_are_the_derivatives_of_the_forces(
        &triangle(0.3),
        &deformed(TRIANGLE),
        &velocities(TRIANGLE),
    )
}

#[test]
fn the_stiffnesses_of_a_quadrilateral_are_the_derivatives_of_its_forces()
-> Result<(), AssertionError> {
    the_stiffnesses_are_the_derivatives_of_the_forces(
        &quadrilateral(0.3),
        &deformed(QUADRILATERAL),
        &velocities(QUADRILATERAL),
    )
}

#[test]
fn the_dampings_of_a_triangle_are_the_derivatives_of_its_forces() -> Result<(), AssertionError> {
    the_dampings_are_the_derivatives_of_the_forces(
        &triangle(0.3),
        &deformed(TRIANGLE),
        &velocities(TRIANGLE),
    )
}

#[test]
fn the_dampings_of_a_quadrilateral_are_the_derivatives_of_its_forces() -> Result<(), AssertionError>
{
    the_dampings_are_the_derivatives_of_the_forces(
        &quadrilateral(0.3),
        &deformed(QUADRILATERAL),
        &velocities(QUADRILATERAL),
    )
}

#[test]
fn the_forces_are_proportional_to_the_thickness() -> Result<(), AssertionError> {
    let (coordinates, velocities) = (deformed(QUADRILATERAL), velocities(QUADRILATERAL));
    let thin = quadrilateral(1.0)
        .nodal_forces(&material(), &coordinates, &velocities)
        .unwrap();
    let thick = quadrilateral(3.0)
        .nodal_forces(&material(), &coordinates, &velocities)
        .unwrap();
    Assert::default().eq_within_tols(&thick, &(thin * 3.0))
}

#[test]
fn a_body_at_rest_has_the_forces_of_the_elastic_model_alone() -> Result<(), AssertionError> {
    use crate::{domain::item::solid::elastic::ElasticItem, math::TensorArray};
    let coordinates = deformed(QUADRILATERAL);
    let at_rest: PlanarElementNodalVelocities<4> = PlanarElementNodalVelocities::zero();
    let viscoelastic =
        ViscoelasticItem::nodal_forces(&quadrilateral(0.3), &material(), &coordinates, &at_rest)
            .unwrap();
    let elastic = ElasticItem::nodal_forces(
        &quadrilateral(0.3),
        &PlaneStrain(AlmansiHamelEulerian {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        }),
        &coordinates,
    )
    .unwrap();
    Assert::default().eq_within_tols(&viscoelastic, &elastic)
}
