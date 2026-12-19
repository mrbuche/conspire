use super::*;
use crate::{
    math::assert::{Assert, AssertionError},
    units::{Area, Length},
};

pub(super) fn triangle(thickness: f64) -> Triangle {
    (
        PlanarElementNodalReferenceCoordinates::<3>::from([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
        Quantity::new(thickness),
    )
        .into()
}

pub(super) fn quadrilateral(thickness: f64) -> Quadrilateral {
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
fn the_thickness_is_the_one_that_the_element_is_made_with() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(triangle(0.3).thickness(), &Quantity::<Length>::new(0.3))?;
    Assert::default().eq_within_tols(
        quadrilateral(0.7).thickness(),
        &Quantity::<Length>::new(0.7),
    )?;
    // The volume is the area times it, so the area follows from the two.
    Assert::default().eq_within_tols(
        triangle(0.3).volume() / triangle(0.3).thickness(),
        &Quantity::<Area>::new(1.0),
    )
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
        triangle(0.01).element.gradient_vectors(),
        triangle(100.0).element.gradient_vectors(),
    )?;
    Assert::default().eq_within_tols(
        quadrilateral(0.01).element.gradient_vectors(),
        quadrilateral(100.0).element.gradient_vectors(),
    )
}

#[test]
fn the_gradient_vectors_of_a_triangle_are_those_of_its_shape_functions()
-> Result<(), AssertionError> {
    let gradient_vectors = triangle(1.0);
    let found = &gradient_vectors.element.gradient_vectors()[0];
    [[-0.5, -1.0], [0.5, 0.0], [0.0, 1.0]]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| {
            (0..2).try_for_each(|axis| {
                Assert::default().eq_within_tols(found[node][axis].value(), &expected[axis])
            })
        })
}
