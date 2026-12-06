#[cfg(test)]
mod test;

use crate::{
    domain::{block::lumped::VolumeItems, item::lumped::VolumeItem},
    fem::{
        block::Block,
        element::{ElementNodalReferenceCoordinates, FiniteElement},
    },
};

impl<C, F, R, H, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize>
    VolumeItems<D> for Block<C, F, G, M, N, P, R, H>
where
    F: VolumeItem<D, Coordinates = ElementNodalReferenceCoordinates<N, D>>
        + FiniteElement<G, M, N, P>,
{
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
}
