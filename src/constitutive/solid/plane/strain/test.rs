use super::*;
use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::hyperviscous::Newtonian,
        multiphysics::{Canonical as ThermalCanonical, ThermoelasticThermalConduction},
        solid::{
            elastic::AlmansiHamelEulerian, hyperelastic::NeoHookean, thermoelastic::AlmansiHamel,
            thermohyperelastic,
        },
        thermal::conduction::Fourier,
    },
    math::{
        Tensor,
        assert::{Assert, AssertionError},
    },
    mechanics::DeformationGradientRate,
    units::{
        PowerPerLengthTemperature, ReciprocalTemperature, ReciprocalTemperatureSquared, Stress,
        Temperature, Viscosity,
    },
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

fn thermoelastic_material() -> AlmansiHamel {
    AlmansiHamel {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
        coefficient_of_thermal_expansion: ReciprocalTemperature::per_kelvin(0.7),
        reference_temperature: Temperature::kelvin(100.0),
    }
}

#[test]
fn the_thermoelastic_responses_are_those_of_the_model() -> Result<(), AssertionError> {
    let model = PlaneStrain(thermoelastic_material());
    let material = thermoelastic_material();
    let temperature = Temperature::kelvin(103.5);
    assert!(
        material
            .first_piola_kirchhoff_stress(&gradient(), temperature)?
            .norm_inf()
            .value()
            > 1.0
    );
    assert!(
        material
            .first_piola_kirchhoff_thermal_tangent(&gradient(), temperature)?
            .norm_inf()
            .value()
            > 1.0
    );
    assert!(
        material
            .first_piola_kirchhoff_mixed_tangent_stiffness(&gradient(), temperature)?
            .norm_inf()
            .value()
            > 1.0
    );
    assert_eq!(
        model.reference_temperature(),
        material.reference_temperature()
    );
    Assert::default().eq_within_tols(
        &model.cauchy_stress(&gradient(), temperature)?,
        &material.cauchy_stress(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.cauchy_tangent_stiffness(&gradient(), temperature)?,
        &material.cauchy_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_stress(&gradient(), temperature)?,
        &material.first_piola_kirchhoff_stress(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_tangent_stiffness(&gradient(), temperature)?,
        &material.first_piola_kirchhoff_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_stress(&gradient(), temperature)?,
        &material.second_piola_kirchhoff_stress(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_tangent_stiffness(&gradient(), temperature)?,
        &material.second_piola_kirchhoff_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.cauchy_thermal_tangent(&gradient(), temperature)?,
        &material.cauchy_thermal_tangent(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_thermal_tangent(&gradient(), temperature)?,
        &material.first_piola_kirchhoff_thermal_tangent(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_thermal_tangent(&gradient(), temperature)?,
        &material.second_piola_kirchhoff_thermal_tangent(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.cauchy_mixed_tangent_stiffness(&gradient(), temperature)?,
        &material.cauchy_mixed_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.cauchy_thermal_tangent_stiffness(&gradient(), temperature)?,
        &material.cauchy_thermal_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_mixed_tangent_stiffness(&gradient(), temperature)?,
        &material.first_piola_kirchhoff_mixed_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
        &material.first_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_mixed_tangent_stiffness(&gradient(), temperature)?,
        &material.second_piola_kirchhoff_mixed_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
        &material.second_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Ok(())
}

#[test]
fn a_plane_strain_model_with_conduction_is_thermoelastic_conduction_in_the_plane_and_in_space() {
    fn in_dimensions<const D: usize>(_: &impl ThermoelasticThermalConduction<D>) {}
    let model: ThermalCanonical<_, Fourier> = (
        PlaneStrain(thermoelastic_material()),
        Fourier {
            thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(1.3),
        },
    )
        .into();
    in_dimensions::<2>(&model);
    in_dimensions::<3>(&model)
}

#[test]
fn the_thermal_tangent_stiffnesses_are_those_of_the_model() -> Result<(), AssertionError> {
    let material = thermohyperelastic::NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
        coefficient_of_thermal_expansion: ReciprocalTemperature::per_kelvin(1.0),
        coefficient_of_thermal_expansion_slope: ReciprocalTemperatureSquared::per_kelvin_squared(
            0.01,
        ),
        reference_temperature: Temperature::kelvin(100.0),
    };
    let model = PlaneStrain(material.clone());
    let temperature = Temperature::kelvin(103.5);
    assert!(
        material
            .first_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?
            .norm_inf()
            .value()
            > 1e-6
    );
    Assert::default().eq_within_tols(
        &model.first_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
        &material.first_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.cauchy_thermal_tangent_stiffness(&gradient(), temperature)?,
        &material.cauchy_thermal_tangent_stiffness(&gradient(), temperature)?,
    )?;
    Assert::default().eq_within_tols(
        &model.second_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
        &material.second_piola_kirchhoff_thermal_tangent_stiffness(&gradient(), temperature)?,
    )
}
