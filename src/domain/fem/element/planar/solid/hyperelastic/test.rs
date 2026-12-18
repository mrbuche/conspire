use super::*;
use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    fem::element::planar::{
        PlanarElementNodalCoordinates, PlanarElementNodalForcesSolid,
        solid::test::{
            STEP, material, moved, quadrilateral_deformed, tolerance, triangle_deformed,
        },
        test::{quadrilateral, triangle},
    },
    math::{Scalar, assert::AssertionError},
};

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

#[test]
fn the_forces_of_a_triangle_are_the_derivatives_of_its_energy() -> Result<(), AssertionError> {
    the_forces_are_the_derivatives_of_the_energy(&triangle(0.3), &triangle_deformed())
}

#[test]
fn the_forces_of_a_quadrilateral_are_the_derivatives_of_its_energy() -> Result<(), AssertionError> {
    the_forces_are_the_derivatives_of_the_energy(&quadrilateral(0.3), &quadrilateral_deformed())
}
