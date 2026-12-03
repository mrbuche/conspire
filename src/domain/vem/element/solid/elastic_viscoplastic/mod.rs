use crate::{
    constitutive::solid::elastic_viscoplastic::ElasticViscoplastic,
    domain::block::element::solid::{
        elastic_viscoplastic::ElasticViscoplasticElement,
        viscoplastic::{ViscoplasticEvolution, ViscoplasticStateVariables},
    },
    math::{Differentiable, Tensor, TensorArray},
    mechanics::{
        DeformationGradient, DeformationGradientPlastic, FirstPiolaKirchhoffStresses,
        FirstPiolaKirchhoffTangentStiffnesses, Forces, Stiffnesses,
    },
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{
            ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidElement,
            SolidVirtualElement, forces, stiffnesses,
        },
    },
};

pub trait ElasticViscoplasticVirtualElement<C, Y>
where
    C: ElasticViscoplastic<Y>,
    Y: Differentiable + Tensor,
    Self: SolidVirtualElement
        + ElasticViscoplasticElement<
            C,
            1,
            Y,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl<T, C, Y> ElasticViscoplasticVirtualElement<C, Y> for T
where
    C: ElasticViscoplastic<Y>,
    Y: Differentiable + Tensor,
    T: SolidVirtualElement
        + ElasticViscoplasticElement<
            C,
            1,
            Y,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl<C, Y> ElasticViscoplasticElement<C, 1, Y> for Element
where
    C: ElasticViscoplastic<Y>,
    Y: Differentiable + Tensor,
{
    type Forces = ElementNodalForcesSolid;
    type Stiffnesses = ElementNodalStiffnessesSolid;
    type Error = VirtualElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &ViscoplasticStateVariables<1, Y>,
    ) -> Result<ElementNodalForcesSolid, VirtualElementError> {
        let stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                let (deformation_gradient_p, _) = state_variable.into();
                constitutive_model
                    .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_p)
            })
            .collect::<Result<FirstPiolaKirchhoffStresses, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientPlastic::identity(),
            )?);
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
        state_variables: &ViscoplasticStateVariables<1, Y>,
    ) -> Result<ElementNodalStiffnessesSolid, VirtualElementError> {
        let tangents = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                let (deformation_gradient_p, _) = state_variable.into();
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                    deformation_gradient,
                    deformation_gradient_p,
                )
            })
            .collect::<Result<FirstPiolaKirchhoffTangentStiffnesses, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientPlastic::identity(),
            )?);
        Ok(stiffnesses::<Stiffnesses, _, _>(
            &tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_stiffnesses(scale))
    }
    fn state_variables_evolution(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &ViscoplasticStateVariables<1, Y>,
    ) -> Result<ViscoplasticEvolution<1, Y>, VirtualElementError> {
        self.deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                constitutive_model.state_variables_evolution(deformation_gradient, state_variable)
            })
            .collect::<Result<ViscoplasticEvolution<1, Y>, _>>()
            .map_err(Into::into)
    }
}
