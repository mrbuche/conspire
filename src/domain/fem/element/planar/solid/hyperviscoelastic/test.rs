use super::*;
use crate::{
    domain::item::solid::{hyperelastic::HyperelasticItem, viscoelastic::ViscoelasticItem},
    fem::element::planar::{
        PlanarElementNodalForcesSolid, PlanarElementNodalVelocities,
        solid::test::{
            HyperviscoelasticMaterial, QUADRILATERAL, STEP, TRIANGLE, deformed,
            hyperviscoelastic_material, material, moved, tolerance,
        },
        test::{quadrilateral, triangle},
    },
    math::{Scalar, assert::AssertionError},
};

fn the_elastic_forces_are_the_derivatives_of_the_energy<E, const N: usize>(
    element: &E,
    coordinates: &PlanarElementNodalCoordinates<N>,
) -> Result<(), AssertionError>
where
    E: HyperviscoelasticItem<
            HyperviscoelasticMaterial,
            Coordinates = PlanarElementNodalCoordinates<N>,
            Velocities = PlanarElementNodalVelocities<N>,
            Forces = PlanarElementNodalForcesSolid<N>,
            Error = FiniteElementError,
        >,
{
    let at_rest = PlanarElementNodalVelocities::<N>::from([[0.0; 2]; N]);
    let forces = ViscoelasticItem::nodal_forces(
        element,
        &hyperviscoelastic_material(),
        coordinates,
        &at_rest,
    )
    .unwrap();
    (0..N).try_for_each(|node| {
        (0..2).try_for_each(|axis| {
            let energy = |by: Scalar| {
                element
                    .helmholtz_free_energy(
                        &hyperviscoelastic_material(),
                        &moved(coordinates, node, axis, by),
                    )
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

#[test]
fn the_elastic_forces_of_a_triangle_are_the_derivatives_of_its_energy() -> Result<(), AssertionError>
{
    the_elastic_forces_are_the_derivatives_of_the_energy(&triangle(0.3), &deformed(TRIANGLE))
}

#[test]
fn the_elastic_forces_of_a_quadrilateral_are_the_derivatives_of_its_energy()
-> Result<(), AssertionError> {
    the_elastic_forces_are_the_derivatives_of_the_energy(
        &quadrilateral(0.3),
        &deformed(QUADRILATERAL),
    )
}

#[test]
fn the_energy_is_that_of_the_elastic_model_of_the_same_material() -> Result<(), AssertionError> {
    let coordinates = deformed(QUADRILATERAL);
    let element = quadrilateral(0.3);
    let hyperviscoelastic = HyperviscoelasticItem::helmholtz_free_energy(
        &element,
        &hyperviscoelastic_material(),
        &coordinates,
    )
    .unwrap();
    let hyperelastic =
        HyperelasticItem::helmholtz_free_energy(&element, &material(), &coordinates).unwrap();
    tolerance(1e-12).eq_within_tols(hyperviscoelastic.value(), &hyperelastic.value())
}

#[test]
fn the_energy_is_proportional_to_the_thickness() -> Result<(), AssertionError> {
    let coordinates = deformed(QUADRILATERAL);
    let thin = HyperviscoelasticItem::helmholtz_free_energy(
        &quadrilateral(1.0),
        &hyperviscoelastic_material(),
        &coordinates,
    )
    .unwrap();
    let thick = HyperviscoelasticItem::helmholtz_free_energy(
        &quadrilateral(3.0),
        &hyperviscoelastic_material(),
        &coordinates,
    )
    .unwrap();
    tolerance(1e-12).eq_within_tols(thick.value(), &(3.0 * thin.value()))
}
