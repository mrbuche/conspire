use super::*;
use crate::{
    math::assert::{Assert, AssertionError},
    units::Rate,
};

fn gradient() -> DeformationGradient {
    [[1.2, 0.3, 0.0], [-0.1, 0.9, 0.0], [0.0, 0.0, 1.0]].into()
}

#[test]
fn the_deformation_gradient_has_no_out_of_plane_stretch_or_shear() -> Result<(), AssertionError> {
    let in_plane: TensorRank2<2, Current, Reference, Dimensionless> =
        [[1.2, 0.3], [-0.1, 0.9]].into();
    Assert::default().eq_within_tols(deformation_gradient(&in_plane), &gradient())
}

#[test]
fn the_rate_of_the_deformation_gradient_has_no_out_of_plane_part() -> Result<(), AssertionError> {
    let in_plane: TensorRank2<2, Current, Reference, Rate> = [[1.2, 0.3], [-0.1, 0.9]].into();
    let rate = deformation_gradient_rate(&in_plane);
    (0..3).try_for_each(|i| {
        (0..3).try_for_each(|j| {
            let expected = if i < 2 && j < 2 {
                in_plane[i][j].value()
            } else {
                0.0
            };
            Assert::default().eq_within_tols(rate[i][j].value(), &expected)
        })
    })
}
