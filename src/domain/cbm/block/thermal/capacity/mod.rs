use crate::{
    cbm::{block::Block, node::Node},
    domain::{block::lumped::LumpedItems, element::lumped::LumpedElement},
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::VolumetricHeatCapacity,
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

impl<C, R> LumpedItems<VolumetricHeatCapacity> for Block<C, R>
where
    Node: LumpedElement<
            VolumetricHeatCapacity,
            Coordinates = ReferenceCoordinate,
            Properties = Quantity<VolumetricHeatCapacity>,
        >,
    R: HeatCapacities,
{
    type Item = Node;
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<VolumetricHeatCapacity> {
        self.density.at(item)
    }
}
