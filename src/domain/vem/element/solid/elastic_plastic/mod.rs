use crate::{
    constitutive::solid::elastic_plastic::{ElasticPlastic, StepError},
    domain::block::element::solid::{
        elastic_plastic::ElasticPlasticElement, plastic::PlasticStateVariables,
    },
    math::{
        Tensor, TensorArray,
        optimize::{Direct, NewtonRaphson, ResidualMerit},
    },
    mechanics::{
        DeformationGradient, DeformationGradientPlastic, FirstPiolaKirchhoffStresses,
        FirstPiolaKirchhoffTangentStiffness, FirstPiolaKirchhoffTangentStiffnesses, Forces,
        Stiffnesses,
    },
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{
            ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidElement,
            SolidVirtualElement, forces, stiffnesses,
        },
    },
};

pub trait ElasticPlasticVirtualElement<C>
where
    C: ElasticPlastic,
    Self: SolidVirtualElement
        + ElasticPlasticElement<
            C,
            1,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl<T, C> ElasticPlasticVirtualElement<C> for T
where
    C: ElasticPlastic,
    T: SolidVirtualElement
        + ElasticPlasticElement<
            C,
            1,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl Element {
    fn elastic_tangent<C>(
        &self,
        constitutive_model: &C,
    ) -> Result<FirstPiolaKirchhoffTangentStiffness, VirtualElementError>
    where
        C: ElasticPlastic,
    {
        Ok(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
            &DeformationGradient::identity(),
            &DeformationGradientPlastic::identity(),
        )?)
    }
}

impl<C> ElasticPlasticElement<C, 1> for Element
where
    C: ElasticPlastic,
{
    type Forces = ElementNodalForcesSolid;
    type Stiffnesses = ElementNodalStiffnessesSolid;
    type Error = VirtualElementError;
    fn nodal_forces_and_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &PlasticStateVariables<1>,
        local_solver: &NewtonRaphson<Direct, impl ResidualMerit>,
    ) -> Result<(ElementNodalForcesSolid, ElementNodalStiffnessesSolid), VirtualElementError> {
        let evaluations = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                constitutive_model
                    .condensed(deformation_gradient, state_variable, local_solver)
                    .map(|(stress, tangent, _)| (stress, tangent))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let stresses = evaluations
            .iter()
            .map(|(stress, _)| stress.clone())
            .collect::<FirstPiolaKirchhoffStresses>();
        let tangents = evaluations
            .into_iter()
            .map(|(_, tangent)| tangent)
            .collect::<FirstPiolaKirchhoffTangentStiffnesses>();
        let scale = self.stabilization_scale(self.elastic_tangent(constitutive_model)?);
        Ok((
            forces::<Forces, _>(
                &stresses,
                self.gradient_vectors(),
                self.integration_weights(),
            ) + self.stabilization_forces(scale, nodal_coordinates),
            stiffnesses::<Stiffnesses, _, _>(
                &tangents,
                self.gradient_vectors(),
                self.integration_weights(),
            ) + self.stabilization_stiffnesses(scale),
        ))
    }
    fn nodal_elastic_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &PlasticStateVariables<1>,
    ) -> Result<ElementNodalStiffnessesSolid, VirtualElementError> {
        let tangents = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                    deformation_gradient,
                    &state_variable.0,
                )
            })
            .collect::<Result<FirstPiolaKirchhoffTangentStiffnesses, _>>()?;
        let scale = self.stabilization_scale(self.elastic_tangent(constitutive_model)?);
        Ok(stiffnesses::<Stiffnesses, _, _>(
            &tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_stiffnesses(scale))
    }
    fn updated_state(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &PlasticStateVariables<1>,
        local_solver: &NewtonRaphson<Direct, impl ResidualMerit>,
    ) -> Result<PlasticStateVariables<1>, VirtualElementError> {
        self.deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                constitutive_model
                    .condensed(deformation_gradient, state_variable, local_solver)
                    .map(|(_, _, state)| state)
            })
            .collect::<Result<_, _>>()
            .map_err(Into::into)
    }
    fn step_error(
        &self,
        constitutive_model: &C,
        nodal_coordinates_old: &ElementNodalCoordinates,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &PlasticStateVariables<1>,
        updated_state: &PlasticStateVariables<1>,
    ) -> Result<StepError, VirtualElementError> {
        let gradients_old = self.deformation_gradients(nodal_coordinates_old);
        let gradients = self.deformation_gradients(nodal_coordinates);
        gradients_old
            .iter()
            .zip(gradients.iter())
            .zip(state_variables.iter().zip(updated_state))
            .try_fold(
                StepError::default(),
                |worst, ((gradient_old, gradient), (state_old, state))| {
                    constitutive_model
                        .step_error(gradient_old, gradient, state_old, state)
                        .map(|error| worst.max(error))
                },
            )
            .map_err(Into::into)
    }
}
