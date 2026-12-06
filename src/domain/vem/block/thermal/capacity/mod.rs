use crate::{
    domain::{
        NodalReferenceCoordinates,
        block::{diffusion::DiffusionItems, lumped::LumpedItems},
        item::lumped::LumpedItem,
        thermal::time_scale::ThermalRateItems,
    },
    math::Quantity,
    units::{HeatCapacity, VolumetricHeatCapacity},
    vem::block::Block,
};
use core::ops::Index;

pub type ElementHeatCapacities = Vec<Quantity<VolumetricHeatCapacity>>;

pub trait HeatCapacities {
    fn at(&self, element: usize) -> Quantity<VolumetricHeatCapacity>;
}

impl HeatCapacities for ElementHeatCapacities {
    fn at(&self, element: usize) -> Quantity<VolumetricHeatCapacity> {
        self[element]
    }
}

impl HeatCapacities for Quantity<VolumetricHeatCapacity> {
    fn at(&self, _element: usize) -> Quantity<VolumetricHeatCapacity> {
        *self
    }
}

impl<C, F, R> Block<C, F, R> {
    pub fn with_heat_capacity<S>(self, heat_capacity: S) -> Block<C, F, S>
    where
        S: HeatCapacities,
    {
        self.with_density(heat_capacity)
    }
}

impl<C, F, R> LumpedItems<VolumetricHeatCapacity, 3> for Block<C, F, R>
where
    F: LumpedItem<
            VolumetricHeatCapacity,
            Coordinates = NodalReferenceCoordinates<3>,
            Properties = Quantity<VolumetricHeatCapacity>,
            Lumped: Index<usize, Output = Quantity<HeatCapacity>>,
        >,
    R: HeatCapacities,
{
    type Lump = Quantity<HeatCapacity>;
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<VolumetricHeatCapacity> {
        self.density().at(item)
    }
}

impl<C, F, R> ThermalRateItems<3> for Block<C, F, R> where
    Self: DiffusionItems<3> + LumpedItems<VolumetricHeatCapacity, 3, Lump = Quantity<HeatCapacity>>
{
}
