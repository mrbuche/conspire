use super::*;
use crate::{
    constitutive::solid::{elastic::Elastic, hyperelastic::NeoHookean},
    math::{
        ContractSecondFourthWithFirst,
        assert::{Assert, AssertionError},
    },
    mechanics::DeformationGradient,
    units::{Stress, Volume},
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

fn gradient_vector(a: f64, b: f64) -> GradientVector<2> {
    [a, b].into()
}

fn padded(a: f64, b: f64) -> GradientVector<3> {
    [a, b, 0.0].into()
}

#[test]
fn the_force_in_two_dimensions_is_the_part_of_the_one_in_three() -> Result<(), AssertionError> {
    let stress = material().first_piola_kirchhoff_stress(&gradient())?;
    let volume = Quantity::new(2.0);
    let found = force(&stress, &gradient_vector(0.5, -1.0), volume);
    let expected = (stress * padded(0.5, -1.0)) * volume;
    (0..2).try_for_each(|i| Assert::default().eq_within_tols(found[i], &expected[i]))
}

#[test]
fn the_force_ignores_the_stress_in_the_dimensions_that_it_does_not_have()
-> Result<(), AssertionError> {
    let stress: FirstPiolaKirchhoffStress =
        [[1.0, 2.0, 9.0], [3.0, 4.0, 9.0], [9.0, 9.0, 9.0]].into();
    let found = force(&stress, &gradient_vector(0.5, -1.0), Quantity::new(2.0));
    Assert::default().eq_within_tols(found[0].value(), &-3.0)?;
    Assert::default().eq_within_tols(found[1].value(), &-5.0)
}

#[test]
fn the_stiffness_in_two_dimensions_is_the_part_of_the_one_in_three() -> Result<(), AssertionError> {
    let tangent = material().first_piola_kirchhoff_tangent_stiffness(&gradient())?;
    let volume: Quantity<Volume> = Quantity::new(2.0);
    let found = restrict::<2, _>(&tangent).contract_second_fourth_with_first(
        &gradient_vector(0.5, -1.0),
        &gradient_vector(-0.3, 0.8),
    ) * volume;
    let expected =
        tangent.contract_second_fourth_with_first(&padded(0.5, -1.0), &padded(-0.3, 0.8)) * volume;
    (0..2).try_for_each(|i| {
        (0..2).try_for_each(|k| Assert::default().eq_within_tols(found[i][k], &expected[i][k]))
    })
}
