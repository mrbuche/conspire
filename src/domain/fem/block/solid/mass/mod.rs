use core::ops::Index;
#[cfg(test)]
mod test;

use crate::{
    domain::{block::lumped::LumpedItems, element::lumped::LumpedElement},
    fem::{
        block::{Block, Densities},
        element::{
            ElementNodalReferenceCoordinates, FiniteElement,
            solid::mass::{IntegrationDensities, MassFiniteElement},
        },
        solid::mass::ConsistentMassElements,
    },
    math::Quantity,
    units::{Density, Mass},
};

pub use crate::domain::solid::mass::{NodalLumpedMasses, NodalMasses};

impl<C, F, R, H, const G: usize, const M: usize, const N: usize, const P: usize>
    ConsistentMassElements for Block<C, F, G, M, N, P, R, H>
where
    F: MassFiniteElement<G, M, N, P>,
    R: Densities<G>,
{
    fn nodal_masses_into(&self, nodal_masses: &mut NodalMasses) {
        self.elements()
            .iter()
            .zip(self.connectivity())
            .enumerate()
            .for_each(|(element_index, (element, element_connectivity))| {
                element
                    .nodal_masses(&self.density().at(element_index))
                    .into_iter()
                    .zip(element_connectivity)
                    .for_each(|(object, &node_a)| {
                        object.into_iter().zip(element_connectivity).for_each(
                            |(nodal_mass, &node_b)| nodal_masses[node_a][node_b] += nodal_mass,
                        )
                    })
            })
    }
}

impl<C, F, R, H, const G: usize, const N: usize, const P: usize> LumpedItems<Density>
    for Block<C, F, G, 3, N, P, R, H>
where
    F: LumpedElement<
            Density,
            Coordinates = ElementNodalReferenceCoordinates<N>,
            Properties = IntegrationDensities<G>,
            Lumped: Index<usize, Output = Quantity<Mass>>,
        > + FiniteElement<G, 3, N, P>,
    R: Densities<G>,
{
    type Lump = Quantity<Mass>;
    type Item = F;
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn properties_of(&self, item: usize) -> IntegrationDensities<G> {
        self.density().at(item)
    }
}
