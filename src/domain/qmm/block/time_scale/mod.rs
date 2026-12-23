use super::Block;
use crate::{
    constitutive::solid::elastic::Elastic,
    domain::{
        ElementModelError, NodalCoordinates, NodalReferenceCoordinates,
        solid::{
            elastic::ElasticElements,
            mass::{LumpedMassElements, NodalLumpedMasses},
            time_scale::TimeScaleElements,
        },
        time_scale::{largest_eigenvalue_by_product, time_scale_from_eigenvalue},
    },
    math::{Quantity, Scalar, Tensor},
    units::{Density, Mass, Time},
};

impl<C> TimeScaleElements<3> for Block<C, Quantity<Density>>
where
    C: Elastic,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        let stiffnesses = self.nodal_stiffnesses(nodal_coordinates)?;
        let mut lumped_masses = NodalLumpedMasses::zero(nodal_coordinates.len());
        self.nodal_lumped_masses_into(reference_coordinates, &mut lumped_masses);
        let masses: Vec<Quantity<Mass>> =
            lumped_masses.iter().flat_map(|&mass| [mass; 3]).collect();
        Ok(time_scale_from_eigenvalue(largest_eigenvalue_by_product(
            masses.len(),
            |vector| {
                let mut product = vec![0.0; vector.len()];
                stiffnesses
                    .iter()
                    .zip(product.chunks_mut(3))
                    .for_each(|(row, product)| {
                        row.entries().for_each(|(node, block)| {
                            let vector = &vector[3 * node..3 * node + 3];
                            block
                                .iter()
                                .zip(product.iter_mut())
                                .for_each(|(block, value)| {
                                    *value += block
                                        .iter()
                                        .zip(vector)
                                        .map(|(entry, component)| entry.value() * component)
                                        .sum::<Scalar>()
                                })
                        })
                    });
                product
            },
            &masses,
        )))
    }
}
