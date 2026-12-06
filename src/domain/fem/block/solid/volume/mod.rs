#[cfg(test)]
mod test;

use crate::{
    domain::{block::lumped::VolumeItems, item::lumped::VolumeItem},
    fem::{
        block::Block,
        element::{ElementNodalReferenceCoordinates, FiniteElement},
    },
};

impl<C, F, R, H, const G: usize, const N: usize, const P: usize> VolumeItems
    for Block<C, F, G, 3, N, P, R, H>
where
    F: VolumeItem<Coordinates = ElementNodalReferenceCoordinates<N>> + FiniteElement<G, 3, N, P>,
{
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
}
