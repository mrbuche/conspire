use super::super::Node;
use crate::{
    domain::element::lumped::LumpedElement,
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{HeatCapacity, VolumetricHeatCapacity},
};

pub trait NodalHeatCapacity {
    fn nodal_heat_capacity(
        &self,
        volumetric_heat_capacity: Quantity<VolumetricHeatCapacity>,
    ) -> Quantity<HeatCapacity>;
}

impl NodalHeatCapacity for Node {
    fn nodal_heat_capacity(
        &self,
        volumetric_heat_capacity: Quantity<VolumetricHeatCapacity>,
    ) -> Quantity<HeatCapacity> {
        volumetric_heat_capacity * self.volume
    }
}

impl LumpedElement<VolumetricHeatCapacity> for Node {
    type Coordinates = ReferenceCoordinate;
    type Properties = Quantity<VolumetricHeatCapacity>;
    type Lumped = [Quantity<HeatCapacity>; 1];
    fn nodal_lumped(&self, &capacity: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        [self.nodal_heat_capacity(capacity)]
    }
}
