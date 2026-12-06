#[cfg(all(test, feature = "fem"))]
pub mod test;

use crate::{
    constitutive::electrical::dielectric::Dielectric,
    fem::element::diffusion::{
        DiffusionFiniteElement, ElementNodalForces, ElementNodalStiffnesses,
    },
    units::Charge,
};

pub type ElementNodalForcesElectrical<const D: usize> = ElementNodalForces<Charge, D>;
pub type ElementNodalStiffnessesElectrical<const D: usize> = ElementNodalStiffnesses<Charge, D>;

pub trait DielectricFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
    const D: usize,
> where
    C: Dielectric<D>,
    Self: DiffusionFiniteElement<C, G, M, N, P, D>,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize, const D: usize>
    DielectricFiniteElement<C, G, M, N, P, D> for T
where
    C: Dielectric<D>,
    T: DiffusionFiniteElement<C, G, M, N, P, D>,
{
}
