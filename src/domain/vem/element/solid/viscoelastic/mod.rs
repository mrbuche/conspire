use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    domain::block::element::solid::viscoelastic::ViscoelasticElement,
    math::{Tensor, TensorArray},
    mechanics::{DeformationGradient, DeformationGradientRate},
    vem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, VirtualElementError,
        solid::{
            ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid,
            SolidElement, SolidVirtualElement,
        },
    },
};

pub trait ViscoelasticVirtualElement<C>
where
    C: Viscoelastic,
    Self: SolidVirtualElement
        + ViscoelasticElement<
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
        + ViscoelasticElement<
            C,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Dampings = ElementNodalDampingsSolid,
            Error = VirtualElementError,
        >,
{
}

impl<C> ViscoelasticElement<C> for Element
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
            .collect::<Result<_, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        Ok(self.projected_forces(stresses) + self.stabilization_forces(scale, nodal_coordinates))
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
            .collect::<Result<_, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        Ok(self.projected_stiffnesses(tangents) + self.stabilization_stiffnesses(scale))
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
            .collect::<Result<_, _>>()?;
        Ok(self.projected_dampings(tangents))
    }
}
