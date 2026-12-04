#[cfg(all(test, feature = "fem"))]
mod test;

use crate::{
    domain::{
        NodalReferenceCoordinates, block::lumped::LumpedItems, element::lumped::LumpedElement,
    },
    math::Quantity,
    units::Density,
    vem::block::{Block, Densities},
};

impl<C, F, R> LumpedItems<Density> for Block<C, F, R>
where
    F: LumpedElement<
            Density,
            Coordinates = NodalReferenceCoordinates<3>,
            Properties = Quantity<Density>,
        >,
    R: Densities,
{
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<Density> {
        self.density().at(item)
    }
}
