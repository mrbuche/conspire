#[cfg(test)]
mod test;

use crate::{
    domain::element::lumped::LumpedElement,
    math::{Quantity, TensorVector},
    units::{HeatCapacity, VolumetricHeatCapacity},
    vem::{
        NodalReferenceCoordinates,
        element::{Element, VirtualElement, solid::mass::lumping_fractions},
    },
};

pub type ElementNodalLumpedHeatCapacities = TensorVector<Quantity<HeatCapacity>>;

impl LumpedElement<VolumetricHeatCapacity> for Element {
    type Coordinates = NodalReferenceCoordinates;
    type Properties = Quantity<VolumetricHeatCapacity>;
    type Lumped = ElementNodalLumpedHeatCapacities;
    fn nodal_lumped(
        &self,
        &capacity: &Self::Properties,
        reference_coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        let total = capacity * self.volume();
        lumping_fractions(self, reference_coordinates)
            .into_iter()
            .map(|fraction| total * fraction)
            .collect()
    }
}
