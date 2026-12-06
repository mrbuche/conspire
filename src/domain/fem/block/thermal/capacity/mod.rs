use crate::{
    domain::{
        block::{diffusion::DiffusionItems, lumped::LumpedItems},
        item::lumped::LumpedItem,
        thermal::time_scale::ThermalRateItems,
    },
    fem::{
        block::Block,
        element::{
            ElementNodalReferenceCoordinates, FiniteElement,
            thermal::capacity::{HeatCapacityFiniteElement, IntegrationHeatCapacities},
        },
        thermal::capacity::{ConsistentHeatCapacityElements, NodalHeatCapacities},
    },
    math::{Quantity, TensorListVec},
    units::{HeatCapacity, VolumetricHeatCapacity},
};
use core::ops::Index;

pub type ElementHeatCapacities<const G: usize> = TensorListVec<Quantity<VolumetricHeatCapacity>, G>;

pub trait HeatCapacities<const G: usize> {
    fn at(&self, element: usize) -> IntegrationHeatCapacities<G>;
}

impl<const G: usize> HeatCapacities<G> for ElementHeatCapacities<G> {
    fn at(&self, element: usize) -> IntegrationHeatCapacities<G> {
        self[element].clone()
    }
}

impl<const G: usize> HeatCapacities<G> for Quantity<VolumetricHeatCapacity> {
    fn at(&self, _element: usize) -> IntegrationHeatCapacities<G> {
        [*self; G].into()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NoHeatCapacity;

impl<C, F, R, H, const G: usize, const M: usize, const N: usize, const P: usize>
    Block<C, F, G, M, N, P, R, H>
{
    pub fn with_heat_capacity<S>(self, heat_capacity: S) -> Block<C, F, G, M, N, P, R, S>
    where
        S: HeatCapacities<G>,
    {
        Block {
            constitutive_model: self.constitutive_model,
            connectivity: self.connectivity,
            elements: self.elements,
            density: self.density,
            heat_capacity,
        }
    }
    pub fn heat_capacity(&self) -> &H {
        &self.heat_capacity
    }
}

impl<C, F, R, H, const G: usize, const M: usize, const N: usize, const P: usize>
    ConsistentHeatCapacityElements for Block<C, F, G, M, N, P, R, H>
where
    F: HeatCapacityFiniteElement<G, M, N, P>,
    H: HeatCapacities<G>,
{
    fn nodal_heat_capacities_into(&self, nodal_heat_capacities: &mut NodalHeatCapacities) {
        self.elements()
            .iter()
            .zip(self.connectivity())
            .enumerate()
            .for_each(|(element_index, (element, element_connectivity))| {
                element
                    .nodal_heat_capacities(&self.heat_capacity().at(element_index))
                    .into_iter()
                    .zip(element_connectivity)
                    .for_each(|(object, &node_a)| {
                        object.into_iter().zip(element_connectivity).for_each(
                            |(nodal_heat_capacity, &node_b)| {
                                nodal_heat_capacities[node_a][node_b] += nodal_heat_capacity
                            },
                        )
                    })
            })
    }
}

impl<C, F, R, H, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize>
    LumpedItems<VolumetricHeatCapacity, D> for Block<C, F, G, M, N, P, R, H>
where
    F: LumpedItem<
            VolumetricHeatCapacity,
            Coordinates = ElementNodalReferenceCoordinates<N, D>,
            Properties = IntegrationHeatCapacities<G>,
            Lumped: Index<usize, Output = Quantity<HeatCapacity>>,
        > + FiniteElement<G, M, N, P>,
    H: HeatCapacities<G>,
{
    type Lump = Quantity<HeatCapacity>;
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn properties_of(&self, item: usize) -> IntegrationHeatCapacities<G> {
        self.heat_capacity().at(item)
    }
}

impl<C, F, R, H, const G: usize, const M: usize, const N: usize, const P: usize, const D: usize>
    ThermalRateItems<D> for Block<C, F, G, M, N, P, R, H>
where
    Self: DiffusionItems<D> + LumpedItems<VolumetricHeatCapacity, D, Lump = Quantity<HeatCapacity>>,
{
}
