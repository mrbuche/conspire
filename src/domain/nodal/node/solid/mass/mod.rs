use super::Node;
use crate::{
    domain::item::lumped::LumpedItem,
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{Density, Mass},
};

impl LumpedItem<Density> for Node {
    type Coordinates = ReferenceCoordinate;
    type Properties = Quantity<Density>;
    type Lumped = [Quantity<Mass>; 1];
    fn nodal_lumped(&self, &density: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        [density * self.volume]
    }
}
