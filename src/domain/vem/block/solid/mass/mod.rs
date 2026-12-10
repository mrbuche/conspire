use core::ops::Index;
#[cfg(all(test, feature = "fem"))]
mod test;

use crate::{
    domain::{
        NodalReferenceCoordinates,
        block::lumped::LumpedItems,
        item::lumped::LumpedItem,
        solid::{elastic::ElasticItems, time_scale::ElasticRateItems},
    },
    math::Quantity,
    units::{Density, Mass},
    vem::block::{Block, Densities},
};

impl<C, F, R> LumpedItems<Density, 3> for Block<C, F, R>
where
    F: LumpedItem<
            Density,
            Coordinates = NodalReferenceCoordinates<3>,
            Properties = Quantity<Density>,
            Lumped: Index<usize, Output = Quantity<Mass>>,
        >,
    R: Densities,
{
    type Lump = Quantity<Mass>;
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<Density> {
        self.density().at(item)
    }
}

impl<C, F, R> ElasticRateItems<3> for Block<C, F, R> where
    Self: ElasticItems<3> + LumpedItems<Density, 3, Lump = Quantity<Mass>>
{
}
