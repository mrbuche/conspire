use crate::{
    domain::item::lumped::LumpedItem,
    fem::element::{
        Element, FiniteElement,
        planar::Planar,
        solid::mass::ConsistentMass,
        thermal::capacity::{
            ElementNodalHeatCapacities, HeatCapacityFiniteElement, IntegrationHeatCapacities,
        },
    },
    units::VolumetricHeatCapacity,
};

impl<const G: usize, const N: usize, const O: usize> LumpedItem<VolumetricHeatCapacity>
    for Planar<G, N, O>
where
    Element<2, G, N, O>: LumpedItem<VolumetricHeatCapacity>,
{
    type Coordinates = <Element<2, G, N, O> as LumpedItem<VolumetricHeatCapacity>>::Coordinates;
    type Properties = <Element<2, G, N, O> as LumpedItem<VolumetricHeatCapacity>>::Properties;
    type Lumped = <Element<2, G, N, O> as LumpedItem<VolumetricHeatCapacity>>::Lumped;
    fn nodal_lumped(
        &self,
        capacities: &Self::Properties,
        coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        self.element.nodal_lumped(capacities, coordinates)
    }
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    HeatCapacityFiniteElement<G, M, N, P> for Planar<G, N, O>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
    Element<2, G, N, O>: HeatCapacityFiniteElement<G, M, N, P>,
{
    fn nodal_heat_capacities(
        &self,
        capacities: &IntegrationHeatCapacities<G>,
    ) -> ElementNodalHeatCapacities<P> {
        self.element.nodal_heat_capacities(capacities)
    }
}
