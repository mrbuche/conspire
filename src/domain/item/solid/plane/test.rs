use super::*;
use crate::{
    constitutive::solid::{elastic::Elastic, hyperelastic::NeoHookean},
    math::{
        ContractSecondFourthWithFirst, Quantity, TensorRank1,
        assert::{Assert, AssertionError},
    },
    units::{Rate, Stress},
};

fn material() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn gradient() -> DeformationGradient {
    [[1.2, 0.3, 0.0], [-0.1, 0.9, 0.0], [0.0, 0.0, 1.0]].into()
}

fn gradient_vector(a: f64, b: f64) -> TensorRank1<2, Reference, ReciprocalLength> {
    [a, b].into()
}

fn padded(a: f64, b: f64) -> TensorRank1<3, Reference, ReciprocalLength> {
    [a, b, 0.0].into()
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

#[test]
fn the_force_is_the_in_plane_part_of_the_three_dimensional_one() -> Result<(), AssertionError> {
    let stress = material().first_piola_kirchhoff_stress(&gradient())?;
    let volume = Quantity::new(2.0);
    let found = force(&stress, &gradient_vector(0.5, -1.0), volume);
    let expected = (&stress * &padded(0.5, -1.0)) * volume;
    (0..2).try_for_each(|i| Assert::default().eq_within_tols(found[i], &expected[i]))
}

#[test]
fn the_force_ignores_the_out_of_plane_stress() -> Result<(), AssertionError> {
    let stress: FirstPiolaKirchhoffStress =
        [[1.0, 2.0, 9.0], [3.0, 4.0, 9.0], [9.0, 9.0, 9.0]].into();
    let found = force(&stress, &gradient_vector(0.5, -1.0), Quantity::new(2.0));
    Assert::default().eq_within_tols(found[0].value(), &-3.0)?;
    Assert::default().eq_within_tols(found[1].value(), &-5.0)
}

#[test]
fn the_stiffness_is_the_in_plane_part_of_the_three_dimensional_one() -> Result<(), AssertionError> {
    let tangent = material().first_piola_kirchhoff_tangent_stiffness(&gradient())?;
    let volume = Quantity::new(2.0);
    let found = stiffness(
        &tangent,
        &gradient_vector(0.5, -1.0),
        &gradient_vector(-0.3, 0.8),
        volume,
    );
    let expected =
        tangent.contract_second_fourth_with_first(&padded(0.5, -1.0), &padded(-0.3, 0.8)) * volume;
    (0..2).try_for_each(|i| {
        (0..2).try_for_each(|k| Assert::default().eq_within_tols(found[i][k], &expected[i][k]))
    })
}
