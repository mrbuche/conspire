use super::*;
use crate::{
    domain::item::solid::SolidItem,
    fem::element::rectilinear::Bar,
    math::assert::{Assert, AssertionError},
    units::{Area, Volume},
};

fn bar() -> Bar {
    (
        RectilinearElementNodalReferenceCoordinates::from([[1.0], [4.0]]),
        Area::square_meters(0.3),
    )
        .into()
}

fn coordinates(array: [[f64; 1]; 2]) -> RectilinearElementNodalCoordinates<2> {
    array.into()
}

#[test]
fn the_volume_is_the_length_times_the_area() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(bar().volume(), &Volume::cubic_meters(0.9))
}

#[test]
fn the_deformation_gradient_stretches_along_the_bar_and_leaves_what_is_across_it()
-> Result<(), AssertionError> {
    let deformation_gradients = bar().deformation_gradients(&coordinates([[1.0], [5.2]]));
    Assert::default().eq_within_tols(
        &deformation_gradients[0],
        &[[1.4, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into(),
    )
}

#[test]
fn the_rate_is_the_difference_of_the_velocities_over_the_reference_length()
-> Result<(), AssertionError> {
    let velocities: RectilinearElementNodalVelocities<2> = [[0.0], [0.6]].into();
    let rates = bar().deformation_gradient_rates(&coordinates([[1.0], [5.2]]), &velocities);
    Assert::default().eq_within_tols(&rates[0], &[[0.2, 0.0, 0.0], [0.0; 3], [0.0; 3]].into())
}
