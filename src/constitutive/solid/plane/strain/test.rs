use super::*;
use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    math::assert::{Assert, AssertionError},
    units::Stress,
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

#[test]
fn the_stresses_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(material());
    Assert::default().eq_within_tols(
        &model.cauchy_stress(&gradient())?,
        &material().cauchy_stress(&gradient())?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_stress(&gradient())?,
        &material().first_piola_kirchhoff_stress(&gradient())?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_stress(&gradient())?,
        &material().second_piola_kirchhoff_stress(&gradient())?,
    )
}

#[test]
fn the_tangents_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(material());
    Assert::default().eq_within_tols(
        &model.cauchy_tangent_stiffness(&gradient())?,
        &material().cauchy_tangent_stiffness(&gradient())?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_tangent_stiffness(&gradient())?,
        &material().first_piola_kirchhoff_tangent_stiffness(&gradient())?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_tangent_stiffness(&gradient())?,
        &material().second_piola_kirchhoff_tangent_stiffness(&gradient())?,
    )
}

#[test]
fn the_energy_and_the_moduli_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(material());
    assert_eq!(model.bulk_modulus(), material().bulk_modulus());
    assert_eq!(model.shear_modulus(), material().shear_modulus());
    Assert::default().eq_within_tols(
        model.helmholtz_free_energy_density(&gradient())?,
        &material().helmholtz_free_energy_density(&gradient())?,
    )
}

#[test]
fn the_out_of_plane_stress_is_whatever_the_model_gives_for_it() {
    let stress = PlaneStrain(material()).cauchy_stress(&gradient()).unwrap();
    assert!(stress[2][2].value().abs() > 1e-6)
}
