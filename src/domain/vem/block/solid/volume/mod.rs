use crate::domain::item::lumped::VolumeItem;
use crate::{
    domain::block::lumped::VolumeItems,
    vem::{NodalReferenceCoordinates, block::Block},
};

impl<C, F, R> VolumeItems for Block<C, F, R>
where
    F: VolumeItem<Coordinates = NodalReferenceCoordinates>,
{
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
}
