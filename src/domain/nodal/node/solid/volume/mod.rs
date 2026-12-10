use super::Node;
use crate::{
    domain::item::lumped::VolumeItem, math::Quantity, mechanics::ReferenceCoordinate, units::Volume,
};

impl<const D: usize> VolumeItem<D> for Node<D> {
    type Coordinates = ReferenceCoordinate<D>;
    fn for_each_sample(
        &self,
        reference_coordinate: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    ) {
        sample(0, reference_coordinate, self.volume())
    }
}
