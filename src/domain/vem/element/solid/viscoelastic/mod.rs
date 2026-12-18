use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    domain::item::solid::viscoelastic::ViscoelasticItem,
    math::{Tensor, TensorArray},
    mechanics::{
        Dampings, DeformationGradient, DeformationGradientRate,
        FirstPiolaKirchhoffRateTangentStiffnesses, FirstPiolaKirchhoffStresses,
        FirstPiolaKirchhoffTangentStiffnesses, Forces, Stiffnesses,
    },
    vem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, VirtualElement,
        VirtualElementError,
        solid::{
            ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid,
            SolidItem, SolidVirtualElement, dampings, forces, stiffnesses,
        },
    },
};

pub trait ViscoelasticVirtualElement<C>
where
    C: Viscoelastic,
    Self: SolidVirtualElement
        + ViscoelasticItem<
            C,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Dampings = ElementNodalDampingsSolid,
            Error = VirtualElementError,
        >,
{
}

impl<T, C> ViscoelasticVirtualElement<C> for T
where
    C: Viscoelastic,
    T: SolidVirtualElement
        + ViscoelasticItem<
            C,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Dampings = ElementNodalDampingsSolid,
            Error = VirtualElementError,
        >,
{
}

impl<C> ViscoelasticItem<C> for Element
where
    C: Viscoelastic,
{
    type Forces = ElementNodalForcesSolid;
    type Stiffnesses = ElementNodalStiffnessesSolid;
    type Dampings = ElementNodalDampingsSolid;
    type Error = VirtualElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<ElementNodalForcesSolid, VirtualElementError> {
        let stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                constitutive_model
                    .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
            })
            .collect::<Result<FirstPiolaKirchhoffStresses, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        let damping_scale = self.stabilization_damping_scale(
            constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?,
        );
        Ok(forces::<Forces, _, _>(
            &stresses,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_forces(scale, nodal_coordinates)
            + self.stabilization_viscous_forces(damping_scale, nodal_velocities))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<ElementNodalStiffnessesSolid, VirtualElementError> {
        let tangents = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                    deformation_gradient,
                    deformation_gradient_rate,
                )
            })
            .collect::<Result<FirstPiolaKirchhoffTangentStiffnesses, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        Ok(stiffnesses::<Stiffnesses, _, _, _>(
            &tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_stiffnesses(scale))
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<ElementNodalDampingsSolid, VirtualElementError> {
        let tangents = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                    deformation_gradient,
                    deformation_gradient_rate,
                )
            })
            .collect::<Result<FirstPiolaKirchhoffRateTangentStiffnesses, _>>()?;
        let damping_scale = self.stabilization_damping_scale(
            constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?,
        );
        Ok(dampings::<Dampings, _, _, _>(
            &tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        ) + self.stabilization_dampings(damping_scale))
    }
}
