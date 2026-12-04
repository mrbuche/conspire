use super::Node;
use crate::{
    domain::element::lumped::LumpedElement,
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{Density, Mass},
};

impl LumpedElement<Density> for Node {
    type Coordinates = ReferenceCoordinate;
    type Properties = Quantity<Density>;
    type Lumped = [Quantity<Mass>; 1];
    fn nodal_lumped(&self, &density: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        [density * self.volume]
    }
}
