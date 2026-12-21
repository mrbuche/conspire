use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    domain::item::solid::viscoelastic::{
        ViscoelasticItem, nodal_dampings_contracted, nodal_forces_contracted,
        nodal_stiffnesses_contracted,
    },
    math::TensorArray,
    mechanics::{DeformationGradient, DeformationGradientRate},
    vem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, VirtualElementError,
        solid::{
            ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid,
            SolidVirtualElement,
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
        let forces = nodal_forces_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?;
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
        Ok(forces
            + self.stabilization_forces(scale, nodal_coordinates)
            + self.stabilization_viscous_forces(damping_scale, nodal_velocities))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<ElementNodalStiffnessesSolid, VirtualElementError> {
        let stiffnesses = nodal_stiffnesses_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        Ok(stiffnesses + self.stabilization_stiffnesses(scale))
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<ElementNodalDampingsSolid, VirtualElementError> {
        let dampings = nodal_dampings_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?;
        let damping_scale = self.stabilization_damping_scale(
            constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?,
        );
        Ok(dampings + self.stabilization_dampings(damping_scale))
    }
}
