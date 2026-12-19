#[cfg(test)]
mod test;

use super::{RectilinearElementNodalForcesSolid, RectilinearElementNodalStiffnessesSolid};
use crate::{
    constitutive::solid::elastic::Elastic,
    domain::{
        error::element::AtPoints,
        item::solid::{
            SolidItem,
            elastic::ElasticItem,
            projection::{forces, stiffnesses},
        },
    },
    fem::element::{Element, FiniteElementError, rectilinear::RectilinearElementNodalCoordinates},
    math::Tensor,
    mechanics::{FirstPiolaKirchhoffStressList, FirstPiolaKirchhoffTangentStiffnessList},
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<C> for Element<1, G, N, O>
where
    C: Elastic,
{
    type Forces = RectilinearElementNodalForcesSolid<N>;
    type Stiffnesses = RectilinearElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &RectilinearElementNodalCoordinates<N>,
    ) -> Result<RectilinearElementNodalForcesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_stress(deformation_gradient)
            })
            .collect_at_points::<FirstPiolaKirchhoffStressList<G>>()?;
        Ok(forces(
            &first_piola_kirchhoff_stresses,
            &self.gradient_vectors,
            &self.integration_weights,
        ))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &RectilinearElementNodalCoordinates<N>,
    ) -> Result<RectilinearElementNodalStiffnessesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_tangent_stiffnesses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(deformation_gradient)
            })
            .collect_at_points::<FirstPiolaKirchhoffTangentStiffnessList<G>>()?;
        Ok(stiffnesses(
            &first_piola_kirchhoff_tangent_stiffnesses,
            &self.gradient_vectors,
            &self.integration_weights,
        ))
    }
}
