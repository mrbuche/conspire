//! Electrical conduction constitutive models.
//!
//! ---
//!
//! Electrical conduction constitutive models are defined by a relation for the current density as a function of the potential gradient, and by the potential from which that current density derives.

#[cfg(test)]
pub mod test;

mod ohmic;

use crate::{
    constitutive::{ConstitutiveError, diffusion::Diffusion, electrical::Electrical},
    mechanics::{CurrentDensity, CurrentDensityTangent, ElectricField},
    units::Current,
};

pub use ohmic::Ohmic;

/// Required methods for electrical conduction constitutive models.
pub trait ElectricalConduction<const D: usize = 3>
where
    Self: Electrical + Diffusion<D, Balance = Current>,
{
    /// Calculates and returns the current density.
    fn current_density(
        &self,
        potential_gradient: &ElectricField<D>,
    ) -> Result<CurrentDensity<D>, ConstitutiveError> {
        self.flux(potential_gradient)
    }
    /// Calculates and returns the tangent to the current density.
    fn current_density_tangent(
        &self,
        potential_gradient: &ElectricField<D>,
    ) -> Result<CurrentDensityTangent<D>, ConstitutiveError> {
        self.tangent(potential_gradient)
    }
}

impl<C, const D: usize> ElectricalConduction<D> for C where
    C: Electrical + Diffusion<D, Balance = Current>
{
}
