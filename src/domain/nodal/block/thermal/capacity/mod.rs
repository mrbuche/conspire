use crate::domain::nodal::block::Block;
use crate::domain::nodal::node::Node;
use crate::{
    domain::{NodalReferenceCoordinates, block::lumped::LumpedItems, item::lumped::LumpedItem},
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{HeatCapacity, VolumetricHeatCapacity},
};

pub type NodalHeatCapacities = Vec<Quantity<VolumetricHeatCapacity>>;

pub trait HeatCapacities {
    fn at(&self, node: usize) -> Quantity<VolumetricHeatCapacity>;
}

impl HeatCapacities for NodalHeatCapacities {
    fn at(&self, node: usize) -> Quantity<VolumetricHeatCapacity> {
        self[node]
    }
}

impl HeatCapacities for Quantity<VolumetricHeatCapacity> {
    fn at(&self, _node: usize) -> Quantity<VolumetricHeatCapacity> {
        *self
    }
}

impl<C, R> Block<C, R> {
    pub fn with_heat_capacity<S>(self, heat_capacity: S) -> Block<C, S>
    where
        S: HeatCapacities,
    {
        self.with_density(heat_capacity)
    }
}

impl<C, R> LumpedItems<VolumetricHeatCapacity, 3> for Block<C, R>
where
    Node: LumpedItem<
            VolumetricHeatCapacity,
            Coordinates = ReferenceCoordinate,
            Properties = Quantity<VolumetricHeatCapacity>,
        >,
    R: HeatCapacities,
{
    type Lump = Quantity<HeatCapacity>;
    type Item = Node;
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<VolumetricHeatCapacity> {
        self.density.at(item)
    }
    fn lumps_of(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<3>,
    ) -> Vec<Quantity<HeatCapacity>> {
        self.shared_lumps::<VolumetricHeatCapacity>(item, reference_coordinates)
    }
}
