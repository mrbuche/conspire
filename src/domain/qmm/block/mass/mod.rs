#[cfg(test)]
mod test;

use super::{Block, Masses};
use crate::{
    domain::{
        NodalReferenceCoordinates,
        solid::mass::{ConsistentMassElements, LumpedMassElements, NodalLumpedMasses, NodalMasses},
    },
    math::{Quantity, Tensor},
    units::{Density, Volume},
};

impl<C, const D: usize> LumpedMassElements<D> for Block<C, Quantity<Density>, D> {
    fn nodal_lumped_masses_into(
        &self,
        _reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_lumped_masses: &mut NodalLumpedMasses,
    ) {
        let Masses {
            inner_products,
            density,
        } = self.density();
        let diagonal = |node: usize| {
            inner_products[node]
                .iter()
                .find(|&&(other, _)| other == node)
                .map_or_else(Quantity::default, |&(_, inner_product)| inner_product)
        };
        let total: Quantity<Volume> = inner_products
            .iter()
            .flatten()
            .map(|&(_, inner_product)| inner_product)
            .sum();
        let trace: Quantity<Volume> = (0..inner_products.len()).map(diagonal).sum();
        let scale = total.ratio(trace).value();
        nodal_lumped_masses
            .iter_mut()
            .enumerate()
            .for_each(|(node, nodal_lumped_mass)| {
                *nodal_lumped_mass += *density * diagonal(node) * scale
            })
    }
}

impl<C, const D: usize> ConsistentMassElements for Block<C, Quantity<Density>, D> {
    fn nodal_masses_into(&self, nodal_masses: &mut NodalMasses) {
        let Masses {
            inner_products,
            density,
        } = self.density();
        inner_products.iter().enumerate().for_each(|(node_a, row)| {
            row.iter().for_each(|&(node_b, inner_product)| {
                nodal_masses[node_a][node_b] += *density * inner_product
            })
        })
    }
}
