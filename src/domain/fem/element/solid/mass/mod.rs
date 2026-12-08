#[cfg(test)]
mod test;

use crate::{
    domain::item::lumped::LumpedItem,
    fem::element::{
        Element, ElementNodalReferenceCoordinates, FiniteElement,
        linear::{LinearElement, LinearFiniteElement},
        stabilized::StabilizedElement,
    },
    math::{Quantity, Tensor, TensorList},
    units::{Density, Mass},
};

pub type IntegrationDensities<const G: usize> = TensorList<Quantity<Density>, G>;
pub type ElementNodalMasses<const D: usize> = TensorList<TensorList<Quantity<Mass>, D>, D>;
pub type ElementNodalLumpedMasses<const D: usize> = TensorList<Quantity<Mass>, D>;

pub trait ConsistentMass {}

pub trait RowSumLumping {}

impl<const G: usize, const N: usize> RowSumLumping for LinearElement<G, N> where
    Self: LinearFiniteElement<G, N>
{
}

impl<const N: usize> RowSumLumping for StabilizedElement<N> {}

impl<const G: usize, const N: usize> RowSumLumping for Element<2, G, N, 1> where
    Self: FiniteElement<G, 2, N, N>
{
}

pub trait DiagonalScaling {}

impl<const G: usize, const N: usize> DiagonalScaling for LinearElement<G, N> where
    Self: LinearFiniteElement<G, N>
{
}

pub trait MassFiniteElement<const G: usize, const M: usize, const N: usize, const P: usize>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
{
    fn nodal_masses(&self, densities: &IntegrationDensities<G>) -> ElementNodalMasses<P>;
}

pub trait DiagonallyScaledMassFiniteElement<
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    Self: FiniteElement<G, M, N, P> + DiagonalScaling,
{
    fn nodal_diagonally_scaled_masses(
        &self,
        densities: &IntegrationDensities<G>,
    ) -> ElementNodalLumpedMasses<P>;
}

impl<const D: usize, const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    MassFiniteElement<G, M, N, P> for Element<D, G, N, O>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
{
    fn nodal_masses(&self, densities: &IntegrationDensities<G>) -> ElementNodalMasses<P> {
        Self::shape_functions_at_integration_points()
            .iter()
            .zip(densities)
            .zip(self.integration_weights())
            .map(|((shape_functions, density), integration_weight)| {
                let mass = density * integration_weight;
                shape_functions
                    .iter()
                    .map(|shape_function_a| {
                        shape_functions
                            .iter()
                            .map(|shape_function_b| mass * (shape_function_a * shape_function_b))
                            .collect()
                    })
                    .collect()
            })
            .sum()
    }
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    DiagonallyScaledMassFiniteElement<G, M, N, P> for Element<3, G, N, O>
where
    Self: FiniteElement<G, M, N, P> + DiagonalScaling,
{
    fn nodal_diagonally_scaled_masses(
        &self,
        densities: &IntegrationDensities<G>,
    ) -> ElementNodalLumpedMasses<P> {
        let diagonals: ElementNodalLumpedMasses<P> = Self::shape_functions_at_integration_points()
            .iter()
            .zip(densities)
            .zip(self.integration_weights())
            .map(|((shape_functions, density), integration_weight)| {
                let mass = density * integration_weight;
                shape_functions
                    .iter()
                    .map(|shape_function| mass * (shape_function * shape_function))
                    .collect()
            })
            .sum();
        let total = densities
            .iter()
            .zip(self.integration_weights())
            .map(|(density, integration_weight)| density * integration_weight)
            .sum::<Quantity<Mass>>();
        let scale = total / diagonals.iter().sum::<Quantity<Mass>>();
        diagonals.iter().map(|diagonal| *diagonal * scale).collect()
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> LumpedItem<Density>
    for Element<D, G, N, O>
where
    Self: FiniteElement<G, D, N, N> + RowSumLumping,
{
    type Coordinates = ElementNodalReferenceCoordinates<N, D>;
    type Properties = IntegrationDensities<G>;
    type Lumped = ElementNodalLumpedMasses<N>;
    fn nodal_lumped(&self, densities: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        Self::shape_functions_at_integration_points()
            .iter()
            .zip(densities)
            .zip(self.integration_weights())
            .map(|((shape_functions, density), integration_weight)| {
                let mass = density * integration_weight;
                shape_functions
                    .iter()
                    .map(|shape_function| mass * shape_function)
                    .collect()
            })
            .sum()
    }
}

impl<const N: usize> LumpedItem<Density> for StabilizedElement<N>
where
    Self: FiniteElement<1, 3, N, N> + RowSumLumping,
{
    type Coordinates = ElementNodalReferenceCoordinates<N>;
    type Properties = IntegrationDensities<1>;
    type Lumped = ElementNodalLumpedMasses<N>;
    fn nodal_lumped(&self, densities: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        self.nodal_volumes()
            .iter()
            .map(|nodal_volume| densities[0] * nodal_volume)
            .collect()
    }
}
