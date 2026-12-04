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

pub trait LumpedHeatCapacityVirtualElement
where
    Self: VirtualElement,
{
    fn nodal_lumped_heat_capacities(
        &self,
        capacity: Quantity<VolumetricHeatCapacity>,
        nodal_reference_coordinates: &NodalReferenceCoordinates,
    ) -> ElementNodalLumpedHeatCapacities;
}

impl LumpedHeatCapacityVirtualElement for Element {
    fn nodal_lumped_heat_capacities(
        &self,
        capacity: Quantity<VolumetricHeatCapacity>,
        nodal_reference_coordinates: &NodalReferenceCoordinates,
    ) -> ElementNodalLumpedHeatCapacities {
        let total = capacity * self.volume();
        lumping_fractions(self, nodal_reference_coordinates)
            .into_iter()
            .map(|fraction| total * fraction)
            .collect()
    }
}

impl LumpedElement<VolumetricHeatCapacity> for Element {
    type Coordinates = NodalReferenceCoordinates;
    type Properties = Quantity<VolumetricHeatCapacity>;
    type Lumped = ElementNodalLumpedHeatCapacities;
    fn nodal_lumped(
        &self,
        &capacity: &Self::Properties,
        reference_coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        LumpedHeatCapacityVirtualElement::nodal_lumped_heat_capacities(
            self,
            capacity,
            reference_coordinates,
        )
    }
}
