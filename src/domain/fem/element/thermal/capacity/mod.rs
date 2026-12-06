use crate::{
    domain::item::lumped::LumpedItem,
    fem::element::{
        Element, ElementNodalReferenceCoordinates, FiniteElement,
        solid::mass::{ConsistentMass, RowSumLumping},
    },
    math::{Quantity, Tensor, TensorList},
    units::{HeatCapacity, VolumetricHeatCapacity},
};

pub type IntegrationHeatCapacities<const G: usize> =
    TensorList<Quantity<VolumetricHeatCapacity>, G>;
pub type ElementNodalHeatCapacities<const D: usize> =
    TensorList<TensorList<Quantity<HeatCapacity>, D>, D>;
pub type ElementNodalLumpedHeatCapacities<const D: usize> = TensorList<Quantity<HeatCapacity>, D>;

pub trait HeatCapacityFiniteElement<const G: usize, const M: usize, const N: usize, const P: usize>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
{
    fn nodal_heat_capacities(
        &self,
        capacities: &IntegrationHeatCapacities<G>,
    ) -> ElementNodalHeatCapacities<P>;
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize, const D: usize>
    HeatCapacityFiniteElement<G, M, N, P> for Element<D, G, N, O>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
{
    fn nodal_heat_capacities(
        &self,
        capacities: &IntegrationHeatCapacities<G>,
    ) -> ElementNodalHeatCapacities<P> {
        Self::shape_functions_at_integration_points()
            .iter()
            .zip(capacities)
            .zip(self.integration_weights())
            .map(|((shape_functions, capacity), integration_weight)| {
                let capacity = capacity * integration_weight;
                shape_functions
                    .iter()
                    .map(|shape_function_a| {
                        shape_functions
                            .iter()
                            .map(|shape_function_b| {
                                capacity * (shape_function_a * shape_function_b)
                            })
                            .collect()
                    })
                    .collect()
            })
            .sum()
    }
}

impl<const G: usize, const N: usize, const O: usize, const D: usize>
    LumpedItem<VolumetricHeatCapacity> for Element<D, G, N, O>
where
    Self: FiniteElement<G, D, N, N> + RowSumLumping,
{
    type Coordinates = ElementNodalReferenceCoordinates<N, D>;
    type Properties = IntegrationHeatCapacities<G>;
    type Lumped = ElementNodalLumpedHeatCapacities<N>;
    fn nodal_lumped(&self, capacities: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        Self::shape_functions_at_integration_points()
            .iter()
            .zip(capacities)
            .zip(self.integration_weights())
            .map(|((shape_functions, capacity), integration_weight)| {
                let capacity = capacity * integration_weight;
                shape_functions
                    .iter()
                    .map(|shape_function| capacity * shape_function)
                    .collect()
            })
            .sum()
    }
}
