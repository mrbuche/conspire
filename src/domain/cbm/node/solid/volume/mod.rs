use super::Node;
use crate::{
    domain::element::lumped::VolumeElement, math::Quantity, mechanics::ReferenceCoordinate,
    units::Volume,
};

impl VolumeElement for Node {
    type Coordinates = ReferenceCoordinate;
    fn for_each_sample(
        &self,
        reference_coordinate: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate, Quantity<Volume>),
    ) {
        sample(0, reference_coordinate, self.volume())
    }
}
