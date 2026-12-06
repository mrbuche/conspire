#[cfg(all(test, feature = "fem"))]
pub mod test;

use crate::{
    constitutive::thermal::conduction::ThermalConduction,
    fem::element::diffusion::{
        DiffusionFiniteElement, ElementNodalForces, ElementNodalStiffnesses,
    },
    units::Power,
};

pub type ElementNodalForcesThermal<const D: usize> = ElementNodalForces<Power, D>;
pub type ElementNodalStiffnessesThermal<const D: usize> = ElementNodalStiffnesses<Power, D>;

pub trait ThermalConductionFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
    const D: usize,
> where
    C: ThermalConduction<D>,
    Self: DiffusionFiniteElement<C, G, M, N, P, D>,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize, const D: usize>
    ThermalConductionFiniteElement<C, G, M, N, P, D> for T
where
    C: ThermalConduction<D>,
    T: DiffusionFiniteElement<C, G, M, N, P, D>,
{
}
