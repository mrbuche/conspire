use super::super::diffusion::DiffusionNode;
use crate::constitutive::thermal::conduction::ThermalConduction;

pub trait ThermalConductionNode<C, const D: usize>
where
    C: ThermalConduction<D>,
    Self: DiffusionNode<C, D>,
{
}

impl<T, C, const D: usize> ThermalConductionNode<C, D> for T
where
    C: ThermalConduction<D>,
    T: DiffusionNode<C, D>,
{
}
