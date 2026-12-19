use crate::{
    domain::item::lumped::LumpedItem,
    fem::element::{
        Element, FiniteElement,
        planar::Planar,
        solid::mass::{
            ConsistentMass, ElementNodalMasses, IntegrationDensities, MassFiniteElement,
            RowSumLumping,
        },
    },
    units::Density,
};

impl<const G: usize, const N: usize> RowSumLumping for Planar<G, N, 1> where
    Element<2, G, N, 1>: RowSumLumping
{
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    MassFiniteElement<G, M, N, P> for Planar<G, N, O>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
    Element<2, G, N, O>: MassFiniteElement<G, M, N, P>,
{
    fn nodal_masses(&self, densities: &IntegrationDensities<G>) -> ElementNodalMasses<P> {
        self.element.nodal_masses(densities)
    }
}

impl<const G: usize, const N: usize, const O: usize> LumpedItem<Density> for Planar<G, N, O>
where
    Element<2, G, N, O>: LumpedItem<Density>,
{
    type Coordinates = <Element<2, G, N, O> as LumpedItem<Density>>::Coordinates;
    type Properties = <Element<2, G, N, O> as LumpedItem<Density>>::Properties;
    type Lumped = <Element<2, G, N, O> as LumpedItem<Density>>::Lumped;
    fn nodal_lumped(
        &self,
        densities: &Self::Properties,
        coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        self.element.nodal_lumped(densities, coordinates)
    }
}
