pub mod capacity;
pub mod conduction;

use crate::{
    fem::element::diffusion::{DiffusiveFiniteElement, ElementNodalFields},
    mechanics::TemperatureGradients,
    units::Power,
};

pub type ElementNodalTemperatures<const D: usize> = ElementNodalFields<Power, D>;

pub trait ThermalFiniteElement<
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
    const D: usize,
> where
    Self: DiffusiveFiniteElement<Power, G, M, N, P, D>,
{
    fn temperature_gradients(
        &self,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> TemperatureGradients<G, D> {
        self.gradients(nodal_temperatures)
    }
}

impl<T, const G: usize, const M: usize, const N: usize, const P: usize, const D: usize>
    ThermalFiniteElement<G, M, N, P, D> for T
where
    T: DiffusiveFiniteElement<Power, G, M, N, P, D>,
{
}
