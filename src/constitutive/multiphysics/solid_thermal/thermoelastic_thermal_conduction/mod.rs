//! Thermoelastic-thermal conduction constitutive models.

pub(crate) mod canonical;

use crate::constitutive::{
    multiphysics::SolidThermal, solid::thermoelastic::Thermoelastic,
    thermal::conduction::ThermalConduction,
};

pub use canonical::Canonical;

/// Required methods for thermoelastic-thermal conduction constitutive models.
///
/// The thermal part is in `D` dimensions of space, which is three unless it is said otherwise,
/// while the solid part is in three dimensions whatever `D` is.
pub trait ThermoelasticThermalConduction<const D: usize = 3>
where
    Self: SolidThermal<Solid: Thermoelastic, Thermal: ThermalConduction<D>>,
{
}

impl<const D: usize, T> ThermoelasticThermalConduction<D> for T where
    T: SolidThermal<Solid: Thermoelastic, Thermal: ThermalConduction<D>>
{
}
