use crate::{
    constitutive::solid::elastic::Elastic,
    domain::block::element::solid::elastic::ElasticElement,
    math::{Tensor, TensorArray},
    mechanics::{
        DeformationGradient, FirstPiolaKirchhoffStresses, FirstPiolaKirchhoffTangentStiffnesses,
        Forces, Stiffnesses,
    },
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{
            ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidElement,
            SolidVirtualElement, forces, stiffnesses,
        },
    },
};

pub trait ElasticVirtualElement<C>
where
    C: Elastic,
    Self: SolidVirtualElement
        + ElasticElement<
            C,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl<T, C> ElasticVirtualElement<C> for T
where
    C: Elastic,
    T: SolidVirtualElement
        + ElasticElement<
            C,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl<C> ElasticElement<C> for Element
where
    C: Elastic,
{
    type Forces = ElementNodalForcesSolid;
    type Stiffnesses = ElementNodalStiffnessesSolid;
    type Error = VirtualElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Result<ElementNodalForcesSolid, VirtualElementError> {
        let stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_stress(deformation_gradient)
            })
            .collect::<Result<FirstPiolaKirchhoffStresses, _>>()?;
        let scale = self.stabilization_scale(
            constitutive_model
                .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?,
        );
        Ok(forces::<Forces, _>(
            &stresses,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_forces(scale, nodal_coordinates))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Result<ElementNodalStiffnessesSolid, VirtualElementError> {
        let tangents = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(deformation_gradient)
            })
            .collect::<Result<FirstPiolaKirchhoffTangentStiffnesses, _>>()?;
        let scale = self.stabilization_scale(
            constitutive_model
                .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?,
        );
        Ok(stiffnesses::<Stiffnesses, _, _>(
            &tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_stiffnesses(scale))
    }
}
