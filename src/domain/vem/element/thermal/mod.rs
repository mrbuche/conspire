pub mod capacity;
pub mod conduction;

use crate::{
    mechanics::TemperatureGradient, units::Power, vem::element::diffusion::DiffusiveVirtualElement,
};

pub use crate::domain::thermal::NodalTemperatures as ElementNodalTemperatures;

pub trait ThermalVirtualElement
where
    Self: DiffusiveVirtualElement<Power>,
{
    fn temperature_gradient(
        &self,
        nodal_temperatures: &ElementNodalTemperatures,
    ) -> TemperatureGradient {
        self.gradient(nodal_temperatures)
    }
}

impl<T> ThermalVirtualElement for T where T: DiffusiveVirtualElement<Power> {}
