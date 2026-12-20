use super::*;
use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    fem::element::planar::{
        PlanarElementNodalCoordinates, PlanarElementNodalForcesSolid,
        PlanarElementNodalStiffnessesSolid,
        solid::test::{
            STEP, material, moved, quadrilateral_deformed, tolerance, triangle_deformed,
        },
        test::{quadrilateral, triangle},
    },
    math::{
        Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
};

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

#[test]
fn the_forces_of_a_triangle_sum_to_zero() -> Result<(), AssertionError> {
    the_forces_sum_to_zero(&triangle(0.3), &triangle_deformed())
}

#[test]
fn the_forces_of_a_quadrilateral_sum_to_zero() -> Result<(), AssertionError> {
    the_forces_sum_to_zero(&quadrilateral(0.3), &quadrilateral_deformed())
}

#[test]
fn the_stiffnesses_of_a_triangle_are_the_derivatives_of_its_forces() -> Result<(), AssertionError> {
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
