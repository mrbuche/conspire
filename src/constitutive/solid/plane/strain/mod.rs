#[cfg(test)]
mod test;

use crate::{
    constitutive::{
        ConstitutiveError,
        fluid::{hyperviscous::Hyperviscous, viscous::Viscous},
        solid::{
            Solid, elastic::Elastic, elastic_hyperviscous::ElasticHyperviscous,
            hyperelastic::Hyperelastic, hyperviscoelastic::Hyperviscoelastic,
            thermoelastic::Thermoelastic, viscoelastic::Viscoelastic,
        },
    },
    math::Quantity,
    mechanics::{
        CauchyMixedTangentStiffness, CauchyRateTangentStiffness, CauchyStress,
        CauchyTangentStiffness, CauchyThermalTangent, CauchyThermalTangentStiffness,
        DeformationGradient, DeformationGradientRate, FirstPiolaKirchhoffMixedTangentStiffness,
        FirstPiolaKirchhoffRateTangentStiffness, FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness, FirstPiolaKirchhoffThermalTangent,
        FirstPiolaKirchhoffThermalTangentStiffness, SecondPiolaKirchhoffMixedTangentStiffness,
        SecondPiolaKirchhoffRateTangentStiffness, SecondPiolaKirchhoffStress,
        SecondPiolaKirchhoffTangentStiffness, SecondPiolaKirchhoffThermalTangent,
        SecondPiolaKirchhoffThermalTangentStiffness,
    },
    units::{Dissipation, EnergyDensity, Stress, Temperature, Viscosity},
};

/// A solid constitutive model in plane strain.
#[derive(Clone, Debug)]
pub struct PlaneStrain<M>(
    /// The three-dimensional model.
    pub M,
);

impl<M> Solid for PlaneStrain<M>
where
    M: Solid,
{
    fn bulk_modulus(&self) -> Quantity<Stress> {
        self.0.bulk_modulus()
    }
    fn shear_modulus(&self) -> Quantity<Stress> {
        self.0.shear_modulus()
    }
}

impl<M> Elastic for PlaneStrain<M>
where
    M: Elastic,
{
    fn cauchy_stress(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<CauchyStress, ConstitutiveError> {
        self.0.cauchy_stress(deformation_gradient)
    }
    fn cauchy_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<CauchyTangentStiffness, ConstitutiveError> {
        self.0.cauchy_tangent_stiffness(deformation_gradient)
    }
    fn first_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<FirstPiolaKirchhoffStress, ConstitutiveError> {
        self.0.first_piola_kirchhoff_stress(deformation_gradient)
    }
    fn first_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<FirstPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_tangent_stiffness(deformation_gradient)
    }
    fn second_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<SecondPiolaKirchhoffStress, ConstitutiveError> {
        self.0.second_piola_kirchhoff_stress(deformation_gradient)
    }
    fn second_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<SecondPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_tangent_stiffness(deformation_gradient)
    }
}

impl<M> Hyperelastic for PlaneStrain<M>
where
    M: Hyperelastic,
{
    fn helmholtz_free_energy_density(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<Quantity<EnergyDensity>, ConstitutiveError> {
        self.0.helmholtz_free_energy_density(deformation_gradient)
    }
}

impl<M> Viscous for PlaneStrain<M>
where
    M: Viscous,
{
    fn bulk_viscosity(&self) -> Quantity<Viscosity> {
        self.0.bulk_viscosity()
    }
    fn shear_viscosity(&self) -> Quantity<Viscosity> {
        self.0.shear_viscosity()
    }
    fn viscous_cauchy_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<CauchyStress, ConstitutiveError> {
        self.0
            .viscous_cauchy_stress(deformation_gradient, deformation_gradient_rate)
    }
    fn viscous_cauchy_rate_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<CauchyRateTangentStiffness, ConstitutiveError> {
        self.0
            .viscous_cauchy_rate_tangent_stiffness(deformation_gradient, deformation_gradient_rate)
    }
    fn viscous_first_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<FirstPiolaKirchhoffStress, ConstitutiveError> {
        self.0
            .viscous_first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
    }
    fn viscous_first_piola_kirchhoff_rate_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<FirstPiolaKirchhoffRateTangentStiffness, ConstitutiveError> {
        self.0.viscous_first_piola_kirchhoff_rate_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
    fn viscous_second_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<SecondPiolaKirchhoffStress, ConstitutiveError> {
        self.0
            .viscous_second_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
    }
    fn viscous_second_piola_kirchhoff_rate_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<SecondPiolaKirchhoffRateTangentStiffness, ConstitutiveError> {
        self.0
            .viscous_second_piola_kirchhoff_rate_tangent_stiffness(
                deformation_gradient,
                deformation_gradient_rate,
            )
    }
    fn viscous_cauchy_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<CauchyTangentStiffness, ConstitutiveError> {
        self.0
            .viscous_cauchy_tangent_stiffness(deformation_gradient, deformation_gradient_rate)
    }
    fn viscous_first_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<FirstPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0.viscous_first_piola_kirchhoff_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
    fn viscous_second_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<SecondPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0.viscous_second_piola_kirchhoff_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
}

impl<M> Viscoelastic for PlaneStrain<M>
where
    M: Viscoelastic,
{
    fn cauchy_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<CauchyStress, ConstitutiveError> {
        self.0
            .cauchy_stress(deformation_gradient, deformation_gradient_rate)
    }
    fn cauchy_rate_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<CauchyRateTangentStiffness, ConstitutiveError> {
        self.0
            .cauchy_rate_tangent_stiffness(deformation_gradient, deformation_gradient_rate)
    }
    fn first_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<FirstPiolaKirchhoffStress, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
    }
    fn first_piola_kirchhoff_rate_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<FirstPiolaKirchhoffRateTangentStiffness, ConstitutiveError> {
        self.0.first_piola_kirchhoff_rate_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
    fn second_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<SecondPiolaKirchhoffStress, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
    }
    fn second_piola_kirchhoff_rate_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<SecondPiolaKirchhoffRateTangentStiffness, ConstitutiveError> {
        self.0.second_piola_kirchhoff_rate_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
    fn cauchy_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<CauchyTangentStiffness, ConstitutiveError> {
        self.0
            .cauchy_tangent_stiffness(deformation_gradient, deformation_gradient_rate)
    }
    fn first_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<FirstPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0.first_piola_kirchhoff_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
    fn second_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<SecondPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0.second_piola_kirchhoff_tangent_stiffness(
            deformation_gradient,
            deformation_gradient_rate,
        )
    }
}

impl<M> Hyperviscous for PlaneStrain<M>
where
    M: Hyperviscous,
{
    fn viscous_dissipation(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<Quantity<Dissipation>, ConstitutiveError> {
        self.0
            .viscous_dissipation(deformation_gradient, deformation_gradient_rate)
    }
}

impl<M> ElasticHyperviscous for PlaneStrain<M>
where
    M: ElasticHyperviscous,
{
    fn dissipation_potential(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<Quantity<Dissipation>, ConstitutiveError> {
        self.0
            .dissipation_potential(deformation_gradient, deformation_gradient_rate)
    }
    fn internal_dissipation(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_rate: &DeformationGradientRate,
    ) -> Result<Quantity<Dissipation>, ConstitutiveError> {
        self.0
            .internal_dissipation(deformation_gradient, deformation_gradient_rate)
    }
}

impl<M> Hyperviscoelastic for PlaneStrain<M>
where
    M: Hyperviscoelastic,
{
    fn helmholtz_free_energy_density(
        &self,
        deformation_gradient: &DeformationGradient,
    ) -> Result<Quantity<EnergyDensity>, ConstitutiveError> {
        self.0.helmholtz_free_energy_density(deformation_gradient)
    }
}

impl<M> Thermoelastic for PlaneStrain<M>
where
    M: Thermoelastic,
{
    fn cauchy_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<CauchyStress, ConstitutiveError> {
        self.0.cauchy_stress(deformation_gradient, temperature)
    }
    fn cauchy_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<CauchyTangentStiffness, ConstitutiveError> {
        self.0
            .cauchy_tangent_stiffness(deformation_gradient, temperature)
    }
    fn first_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<FirstPiolaKirchhoffStress, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_stress(deformation_gradient, temperature)
    }
    fn first_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<FirstPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_tangent_stiffness(deformation_gradient, temperature)
    }
    fn second_piola_kirchhoff_stress(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<SecondPiolaKirchhoffStress, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_stress(deformation_gradient, temperature)
    }
    fn second_piola_kirchhoff_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<SecondPiolaKirchhoffTangentStiffness, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_tangent_stiffness(deformation_gradient, temperature)
    }
    fn cauchy_thermal_tangent(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<CauchyThermalTangent, ConstitutiveError> {
        self.0
            .cauchy_thermal_tangent(deformation_gradient, temperature)
    }
    fn first_piola_kirchhoff_thermal_tangent(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<FirstPiolaKirchhoffThermalTangent, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_thermal_tangent(deformation_gradient, temperature)
    }
    fn second_piola_kirchhoff_thermal_tangent(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<SecondPiolaKirchhoffThermalTangent, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_thermal_tangent(deformation_gradient, temperature)
    }
    fn cauchy_mixed_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<CauchyMixedTangentStiffness, ConstitutiveError> {
        self.0
            .cauchy_mixed_tangent_stiffness(deformation_gradient, temperature)
    }
    fn cauchy_thermal_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<CauchyThermalTangentStiffness, ConstitutiveError> {
        self.0
            .cauchy_thermal_tangent_stiffness(deformation_gradient, temperature)
    }
    fn first_piola_kirchhoff_mixed_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<FirstPiolaKirchhoffMixedTangentStiffness, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_mixed_tangent_stiffness(deformation_gradient, temperature)
    }
    fn first_piola_kirchhoff_thermal_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<FirstPiolaKirchhoffThermalTangentStiffness, ConstitutiveError> {
        self.0
            .first_piola_kirchhoff_thermal_tangent_stiffness(deformation_gradient, temperature)
    }
    fn second_piola_kirchhoff_mixed_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<SecondPiolaKirchhoffMixedTangentStiffness, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_mixed_tangent_stiffness(deformation_gradient, temperature)
    }
    fn second_piola_kirchhoff_thermal_tangent_stiffness(
        &self,
        deformation_gradient: &DeformationGradient,
        temperature: Quantity<Temperature>,
    ) -> Result<SecondPiolaKirchhoffThermalTangentStiffness, ConstitutiveError> {
        self.0
            .second_piola_kirchhoff_thermal_tangent_stiffness(deformation_gradient, temperature)
    }
    fn reference_temperature(&self) -> Quantity<Temperature> {
        self.0.reference_temperature()
    }
}
