use super::*;
use crate::{
    constitutive::{
        canonical::Canonical, fluid::hyperviscous::Newtonian, solid::elastic::AlmansiHamelEulerian,
    },
    fem::element::planar::{
        solid::test::{
            QUADRILATERAL, STEP, TRIANGLE, deformed, moved, sped, tolerance, velocities,
        },
        test::{quadrilateral, triangle},
    },
    math::{
        Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Stress, Viscosity},
};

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
