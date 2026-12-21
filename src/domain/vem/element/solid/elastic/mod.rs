use crate::{
    constitutive::solid::elastic::Elastic,
    domain::item::solid::elastic::{
        ElasticItem, nodal_forces_contracted, nodal_stiffnesses_contracted,
    },
    math::TensorArray,
    mechanics::DeformationGradient,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElementError,
        solid::{ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidVirtualElement},
    },
};

pub trait ElasticVirtualElement<C>
where
    C: Elastic,
    Self: SolidVirtualElement
        + ElasticItem<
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
        + ElasticItem<
            C,
            Forces = ElementNodalForcesSolid,
            Stiffnesses = ElementNodalStiffnessesSolid,
            Error = VirtualElementError,
        >,
{
}

impl<C> ElasticItem<C> for Element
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
        let forces = nodal_forces_contracted(self, constitutive_model, nodal_coordinates)?;
        let scale = self.stabilization_scale(
            constitutive_model
                .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?,
        );
        Ok(forces + self.stabilization_forces(scale, nodal_coordinates))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Result<ElementNodalStiffnessesSolid, VirtualElementError> {
        let stiffnesses =
            nodal_stiffnesses_contracted(self, constitutive_model, nodal_coordinates)?;
        let scale = self.stabilization_scale(
            constitutive_model
                .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?,
        );
        Ok(stiffnesses + self.stabilization_stiffnesses(scale))
    }
}
