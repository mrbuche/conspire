use super::*;
use crate::{
    domain::item::solid::viscoelastic::ViscoelasticItem,
    fem::element::planar::{
        PlanarElementNodalForcesSolid,
        solid::test::{
            HyperviscoelasticMaterial, QUADRILATERAL, STEP, TRIANGLE, deformed,
            hyperviscoelastic_material, sped, tolerance, velocities,
        },
        test::{quadrilateral, triangle},
    },
    math::{Scalar, assert::AssertionError},
};

fn the_viscous_forces_are_the_derivatives_of_the_dissipation<E, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    velocities: &PlanarElementNodalVelocities<N>,
) -> Result<(), AssertionError>
where
    E: ElasticHyperviscousItem<
            HyperviscoelasticMaterial,
            Coordinates = PlanarElementNodalCoordinates<N>,
            Velocities = PlanarElementNodalVelocities<N>,
            Forces = PlanarElementNodalForcesSolid<N>,
            Error = FiniteElementError,
        >,
{
    let at_rest = PlanarElementNodalVelocities::<N>::from([[0.0; 2]; N]);
    let elastic = ViscoelasticItem::nodal_forces(
        element,
        &hyperviscoelastic_material(),
        coordinates,
        &at_rest,
    )
    .unwrap();
    let forces = ViscoelasticItem::nodal_forces(
        element,
        &hyperviscoelastic_material(),
        coordinates,
        velocities,
    )
    .unwrap();
    (0..N).try_for_each(|node| {
        (0..2).try_for_each(|axis| {
            let dissipation = |by: Scalar| {
                element
                    .viscous_dissipation(
                        &hyperviscoelastic_material(),
                        coordinates,
                        &sped(velocities, node, axis, by),
                    )
                    .unwrap()
                    .value()
            };
            let viscous = forces[node][axis].value() - elastic[node][axis].value();
            tolerance(1e-6).eq_within_tols(
                viscous,
                &((dissipation(STEP) - dissipation(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

fn the_forces_are_the_derivatives_of_the_dissipation_potential<E, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
    velocities: &PlanarElementNodalVelocities<N>,
) -> Result<(), AssertionError>
where
    E: ElasticHyperviscousItem<
            HyperviscoelasticMaterial,
            Coordinates = PlanarElementNodalCoordinates<N>,
            Velocities = PlanarElementNodalVelocities<N>,
            Forces = PlanarElementNodalForcesSolid<N>,
            Error = FiniteElementError,
        >,
{
    let forces = ViscoelasticItem::nodal_forces(
        element,
        &hyperviscoelastic_material(),
        coordinates,
        velocities,
    )
    .unwrap();
    (0..N).try_for_each(|node| {
        (0..2).try_for_each(|axis| {
            let potential = |by: Scalar| {
                element
                    .dissipation_potential(
                        &hyperviscoelastic_material(),
                        coordinates,
                        &sped(velocities, node, axis, by),
                    )
                    .unwrap()
                    .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[node][axis].value(),
                &((potential(STEP) - potential(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn the_viscous_forces_of_a_triangle_are_the_derivatives_of_its_dissipation()
-> Result<(), AssertionError> {
    the_viscous_forces_are_the_derivatives_of_the_dissipation(
        &triangle(0.3),
        &deformed(TRIANGLE),
        &velocities(TRIANGLE),
    )
}

#[test]
fn the_viscous_forces_of_a_quadrilateral_are_the_derivatives_of_its_dissipation()
-> Result<(), AssertionError> {
    the_viscous_forces_are_the_derivatives_of_the_dissipation(
        &quadrilateral(0.3),
        &deformed(QUADRILATERAL),
        &velocities(QUADRILATERAL),
    )
}

#[test]
fn the_forces_of_a_triangle_are_the_derivatives_of_its_dissipation_potential()
-> Result<(), AssertionError> {
    the_forces_are_the_derivatives_of_the_dissipation_potential(
        &triangle(0.3),
        &deformed(TRIANGLE),
        &velocities(TRIANGLE),
    )
}

#[test]
fn the_forces_of_a_quadrilateral_are_the_derivatives_of_its_dissipation_potential()
-> Result<(), AssertionError> {
    the_forces_are_the_derivatives_of_the_dissipation_potential(
        &quadrilateral(0.3),
        &deformed(QUADRILATERAL),
        &velocities(QUADRILATERAL),
    )
}

#[test]
fn the_dissipation_is_proportional_to_the_thickness() -> Result<(), AssertionError> {
    let (coordinates, velocities) = (deformed(QUADRILATERAL), velocities(QUADRILATERAL));
    let thin = ElasticHyperviscousItem::viscous_dissipation(
        &quadrilateral(1.0),
        &hyperviscoelastic_material(),
        &coordinates,
        &velocities,
    )
    .unwrap();
    let thick = ElasticHyperviscousItem::viscous_dissipation(
        &quadrilateral(3.0),
        &hyperviscoelastic_material(),
        &coordinates,
        &velocities,
    )
    .unwrap();
    tolerance(1e-12).eq_within_tols(thick.value(), &(3.0 * thin.value()))
}

#[test]
fn a_body_at_rest_dissipates_nothing() -> Result<(), AssertionError> {
    let at_rest = PlanarElementNodalVelocities::<4>::from([[0.0; 2]; 4]);
    let dissipation = ElasticHyperviscousItem::viscous_dissipation(
        &quadrilateral(0.3),
        &hyperviscoelastic_material(),
        &deformed(QUADRILATERAL),
        &at_rest,
    )
    .unwrap();
    tolerance(1e-12).eq_within_tols(dissipation.value(), &0.0)
}
