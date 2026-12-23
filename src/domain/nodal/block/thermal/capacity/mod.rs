use crate::domain::nodal::block::{Block, solid::density::TakeDensity};
use crate::domain::nodal::node::Node;
use crate::{
    domain::{NodalReferenceCoordinates, block::lumped::LumpedItems},
    math::Quantity,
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

impl<C, R, const D: usize> Block<C, R, D> {
    pub fn with_heat_capacity<S>(self, heat_capacity: S) -> Block<C, R::Output, D>
    where
        S: HeatCapacities,
        R: TakeDensity<S>,
    {
        self.with_density(heat_capacity)
    }
}

impl<C, R, const D: usize> LumpedItems<VolumetricHeatCapacity, D> for Block<C, R, D>
where
    R: HeatCapacities,
{
    type Lump = Quantity<HeatCapacity>;
    type Item = Node<D>;
    fn item(&self, item: usize) -> &Node<D> {
        &self.nodes[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<VolumetricHeatCapacity> {
        self.density.at(item)
    }
    fn lumps_of(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
    ) -> Vec<Quantity<HeatCapacity>> {
        self.shared_lumps::<VolumetricHeatCapacity>(item, reference_coordinates)
    }
}
