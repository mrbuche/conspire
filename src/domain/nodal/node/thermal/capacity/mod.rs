use super::super::Node;
use crate::{
    domain::item::lumped::LumpedItem,
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{HeatCapacity, VolumetricHeatCapacity},
};

impl LumpedItem<VolumetricHeatCapacity> for Node {
    type Coordinates = ReferenceCoordinate;
    type Properties = Quantity<VolumetricHeatCapacity>;
    type Lumped = [Quantity<HeatCapacity>; 1];
    fn nodal_lumped(&self, &capacity: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        [capacity * self.volume]
    }
}
