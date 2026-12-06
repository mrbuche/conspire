pub mod capacity;
pub mod conduction;

use super::diffusion::DiffusiveNode;
use crate::{domain::thermal::NodalTemperatures, mechanics::TemperatureGradient, units::Power};

pub trait ThermalNode<const D: usize>
where
    Self: DiffusiveNode<Power, D>,
{
    fn temperature_gradient(
        &self,
        nodal_temperatures: &NodalTemperatures,
    ) -> TemperatureGradient<D> {
        self.gradient(nodal_temperatures)
    }
}

impl<T, const D: usize> ThermalNode<D> for T where T: DiffusiveNode<Power, D> {}
