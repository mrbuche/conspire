use super::*;
use crate::{
    math::assert::{Assert, AssertionError},
    units::Rate,
};

fn gradient() -> DeformationGradient {
    [[1.2, 0.3, 0.0], [-0.1, 0.9, 0.0], [0.0, 0.0, 1.0]].into()
}

#[test]
fn the_deformation_gradient_of_two_dimensions_has_no_out_of_plane_stretch_or_shear()
-> Result<(), AssertionError> {
    let in_plane: TensorRank2<2, Current, Reference, Dimensionless> =
        [[1.2, 0.3], [-0.1, 0.9]].into();
    Assert::default().eq_within_tols(deformation_gradient(&in_plane), &gradient())
}

#[test]
fn the_rate_of_the_deformation_gradient_of_two_dimensions_has_no_out_of_plane_part()
-> Result<(), AssertionError> {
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

#[test]
fn the_deformation_gradient_of_three_dimensions_is_itself() -> Result<(), AssertionError> {
    let in_space: TensorRank2<3, Current, Reference, Dimensionless> =
        [[1.2, 0.3, 0.1], [-0.1, 0.9, 0.2], [0.05, -0.2, 1.1]].into();
    Assert::default().eq_within_tols(
        deformation_gradient(&in_space),
        &DeformationGradient::from([[1.2, 0.3, 0.1], [-0.1, 0.9, 0.2], [0.05, -0.2, 1.1]]),
    )
}

#[test]
fn the_deformation_gradient_of_one_dimension_stretches_only_that_one() -> Result<(), AssertionError>
{
    let in_line: TensorRank2<1, Current, Reference, Dimensionless> = [[1.2]].into();
    Assert::default().eq_within_tols(
        deformation_gradient(&in_line),
        &DeformationGradient::from([[1.2, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
}

#[test]
fn restricting_an_embedded_deformation_gradient_gives_it_back() -> Result<(), AssertionError> {
    let in_plane: TensorRank2<2, Current, Reference, Dimensionless> =
        [[1.2, 0.3], [-0.1, 0.9]].into();
    Assert::default().eq_within_tols(deformation_gradient(&in_plane).restrict::<2>(), &in_plane)
}
