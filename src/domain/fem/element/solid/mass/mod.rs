#[cfg(test)]
mod test;

use crate::{
    domain::element::lumped::LumpedElement,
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

pub trait LumpedMassFiniteElement<const G: usize, const M: usize, const N: usize, const P: usize>
where
    Self: FiniteElement<G, M, N, P> + RowSumLumping,
{
    fn nodal_lumped_masses(
        &self,
        densities: &IntegrationDensities<G>,
    ) -> ElementNodalLumpedMasses<P>;
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    MassFiniteElement<G, M, N, P> for Element<3, G, N, O>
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
    LumpedMassFiniteElement<G, M, N, P> for Element<3, G, N, O>
where
    Self: FiniteElement<G, M, N, P> + RowSumLumping,
{
    fn nodal_lumped_masses(
        &self,
        densities: &IntegrationDensities<G>,
    ) -> ElementNodalLumpedMasses<P> {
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

impl<const N: usize> LumpedMassFiniteElement<1, 3, N, N> for StabilizedElement<N>
where
    Self: FiniteElement<1, 3, N, N>,
{
    fn nodal_lumped_masses(
        &self,
        densities: &IntegrationDensities<1>,
    ) -> ElementNodalLumpedMasses<N> {
        self.nodal_volumes()
            .iter()
            .map(|nodal_volume| densities[0] * nodal_volume)
            .collect()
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

impl<const G: usize, const N: usize, const O: usize> LumpedElement<Density> for Element<3, G, N, O>
where
    Self: LumpedMassFiniteElement<G, 3, N, N>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N>;
    type Properties = IntegrationDensities<G>;
    type Lumped = ElementNodalLumpedMasses<N>;
    fn nodal_lumped(&self, densities: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        LumpedMassFiniteElement::<G, 3, N, N>::nodal_lumped_masses(self, densities)
    }
}

impl<const N: usize> LumpedElement<Density> for StabilizedElement<N>
where
    Self: LumpedMassFiniteElement<1, 3, N, N>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N>;
    type Properties = IntegrationDensities<1>;
    type Lumped = ElementNodalLumpedMasses<N>;
    fn nodal_lumped(&self, densities: &Self::Properties, _: &Self::Coordinates) -> Self::Lumped {
        LumpedMassFiniteElement::<1, 3, N, N>::nodal_lumped_masses(self, densities)
    }
}
