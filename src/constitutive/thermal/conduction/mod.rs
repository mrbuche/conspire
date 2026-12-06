//! Thermal conduction constitutive models.
//!
//! ---
//!
//! Thermal conduction constitutive models are defined by a relation for the heat flux as a function of the temperature gradient, and by the potential from which that heat flux derives.

#[cfg(test)]
pub mod test;

mod fourier;

use crate::{
    constitutive::{ConstitutiveError, diffusion::Diffusion, thermal::Thermal},
    mechanics::{HeatFlux, HeatFluxTangent, TemperatureGradient},
    units::Power,
};

pub use fourier::Fourier;

/// Required methods for thermal conduction constitutive models.
pub trait ThermalConduction<const D: usize = 3>
where
    Self: Thermal + Diffusion<D, Balance = Power>,
{
    /// Calculates and returns the heat flux.
    fn heat_flux(
        &self,
        temperature_gradient: &TemperatureGradient<D>,
    ) -> Result<HeatFlux<D>, ConstitutiveError> {
        self.flux(temperature_gradient)
    }
    /// Calculates and returns the tangent to the heat flux.
    fn heat_flux_tangent(
        &self,
        temperature_gradient: &TemperatureGradient<D>,
    ) -> Result<HeatFluxTangent<D>, ConstitutiveError> {
        self.tangent(temperature_gradient)
    }
}

impl<C, const D: usize> ThermalConduction<D> for C where C: Thermal + Diffusion<D, Balance = Power> {}
