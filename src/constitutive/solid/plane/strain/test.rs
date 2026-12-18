use super::*;
use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::hyperviscous::Newtonian,
        solid::{elastic::AlmansiHamelEulerian, hyperelastic::NeoHookean},
    },
    math::assert::{Assert, AssertionError},
    mechanics::DeformationGradientRate,
    units::{Stress, Viscosity},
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

fn viscoelastic_material() -> Canonical<AlmansiHamelEulerian, Newtonian> {
    Canonical::from((
        AlmansiHamelEulerian {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        },
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    ))
}

fn gradient_rate() -> DeformationGradientRate {
    [[0.16, 0.17, 0.0], [0.11, 0.17, 0.0], [0.0, 0.0, 0.0]].into()
}

#[test]
fn the_viscoelastic_stresses_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(viscoelastic_material());
    let inner = viscoelastic_material();
    let (f, r) = (gradient(), gradient_rate());
    Assert::default().eq_within_tols(
        &Viscoelastic::cauchy_stress(&model, &f, &r)?,
        &Viscoelastic::cauchy_stress(&inner, &f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &Viscoelastic::first_piola_kirchhoff_stress(&model, &f, &r)?,
        &Viscoelastic::first_piola_kirchhoff_stress(&inner, &f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &Viscoelastic::second_piola_kirchhoff_stress(&model, &f, &r)?,
        &Viscoelastic::second_piola_kirchhoff_stress(&inner, &f, &r)?,
    )
}

#[test]
fn the_viscoelastic_tangents_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(viscoelastic_material());
    let inner = viscoelastic_material();
    let (f, r) = (gradient(), gradient_rate());
    Assert::default().eq_within_tols(
        &Viscoelastic::cauchy_tangent_stiffness(&model, &f, &r)?,
        &Viscoelastic::cauchy_tangent_stiffness(&inner, &f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &Viscoelastic::first_piola_kirchhoff_tangent_stiffness(&model, &f, &r)?,
        &Viscoelastic::first_piola_kirchhoff_tangent_stiffness(&inner, &f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &Viscoelastic::second_piola_kirchhoff_tangent_stiffness(&model, &f, &r)?,
        &Viscoelastic::second_piola_kirchhoff_tangent_stiffness(&inner, &f, &r)?,
    )
}

#[test]
fn the_viscoelastic_rate_tangents_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(viscoelastic_material());
    let inner = viscoelastic_material();
    let (f, r) = (gradient(), gradient_rate());
    Assert::default().eq_within_tols(
        &Viscoelastic::cauchy_rate_tangent_stiffness(&model, &f, &r)?,
        &Viscoelastic::cauchy_rate_tangent_stiffness(&inner, &f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &Viscoelastic::first_piola_kirchhoff_rate_tangent_stiffness(&model, &f, &r)?,
        &Viscoelastic::first_piola_kirchhoff_rate_tangent_stiffness(&inner, &f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &Viscoelastic::second_piola_kirchhoff_rate_tangent_stiffness(&model, &f, &r)?,
        &Viscoelastic::second_piola_kirchhoff_rate_tangent_stiffness(&inner, &f, &r)?,
    )
}

#[test]
fn the_viscosities_and_the_viscous_stresses_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(viscoelastic_material());
    let inner = viscoelastic_material();
    let (f, r) = (gradient(), gradient_rate());
    assert_eq!(model.bulk_viscosity(), inner.bulk_viscosity());
    assert_eq!(model.shear_viscosity(), inner.shear_viscosity());
    Assert::default().eq_within_tols(
        &model.viscous_first_piola_kirchhoff_stress(&f, &r)?,
        &inner.viscous_first_piola_kirchhoff_stress(&f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        &model.viscous_first_piola_kirchhoff_rate_tangent_stiffness(&f, &r)?,
        &inner.viscous_first_piola_kirchhoff_rate_tangent_stiffness(&f, &r)?,
    )
}

fn hyperviscoelastic_material() -> Canonical<NeoHookean, Newtonian> {
    Canonical::from((
        material(),
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    ))
}

#[test]
fn the_viscous_dissipation_is_that_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(hyperviscoelastic_material());
    let inner = hyperviscoelastic_material();
    let (f, r) = (gradient(), gradient_rate());
    Assert::default().eq_within_tols(
        model.viscous_dissipation(&f, &r)?,
        &inner.viscous_dissipation(&f, &r)?,
    )
}

#[test]
fn the_dissipation_potential_and_the_internal_dissipation_are_those_of_the_model()
-> Result<(), AssertionError> {
    let model = PlaneStrain(hyperviscoelastic_material());
    let inner = hyperviscoelastic_material();
    let (f, r) = (gradient(), gradient_rate());
    Assert::default().eq_within_tols(
        model.dissipation_potential(&f, &r)?,
        &inner.dissipation_potential(&f, &r)?,
    )?;
    Assert::default().eq_within_tols(
        model.internal_dissipation(&f, &r)?,
        &inner.internal_dissipation(&f, &r)?,
    )
}

#[test]
fn the_energy_of_a_hyperviscoelastic_model_is_that_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(hyperviscoelastic_material());
    let inner = hyperviscoelastic_material();
    Assert::default().eq_within_tols(
        Hyperviscoelastic::helmholtz_free_energy_density(&model, &gradient())?,
        &Hyperviscoelastic::helmholtz_free_energy_density(&inner, &gradient())?,
    )
}
