#[cfg(test)]
mod test;

use super::{PlanarElementNodalForcesSolid, PlanarElementNodalStiffnessesSolid};
use crate::{
    constitutive::solid::{PlaneStrain, elastic::Elastic},
    domain::{
        error::element::AtPoints,
        item::solid::{
            SolidItem,
            elastic::ElasticItem,
            projection::{forces, stiffnesses},
        },
    },
    fem::element::{
        Element, FiniteElementError,
        planar::{Planar, PlanarElementNodalCoordinates},
    },
    math::Tensor,
    mechanics::{FirstPiolaKirchhoffStressList, FirstPiolaKirchhoffTangentStiffnessList},
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Elastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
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
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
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

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Elastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        self.element
            .nodal_forces(constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        self.element
            .nodal_stiffnesses(constitutive_model, nodal_coordinates)
    }
}
