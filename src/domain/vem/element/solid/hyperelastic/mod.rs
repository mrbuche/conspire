use crate::math::Quantity;
use crate::{
    constitutive::solid::hyperelastic::Hyperelastic,
    domain::item::solid::{hyperelastic::HyperelasticItem, integration::integrate},
    math::{Tensor, TensorArray},
    mechanics::DeformationGradient,
    units::Energy,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{SolidItem, elastic::ElasticVirtualElement},
    },
};

pub trait HyperelasticVirtualElement<C>
where
    C: Hyperelastic,
    Self: ElasticVirtualElement<C> + HyperelasticItem<C>,
{
}

impl<T, C> HyperelasticVirtualElement<C> for T
where
    C: Hyperelastic,
    T: ElasticVirtualElement<C> + HyperelasticItem<C>,
{
}

impl<C> HyperelasticItem<C> for Element
where
    C: Hyperelastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Result<Quantity<Energy>, VirtualElementError> {
        let polyhedron_energy: Quantity<Energy> = integrate(
            self.deformation_gradients(nodal_coordinates)
                .iter()
                .map(|deformation_gradient| {
                    constitutive_model.helmholtz_free_energy_density(deformation_gradient)
                }),
            self.integration_weights(),
        )?;
        let scale = self.stabilization_scale(
            constitutive_model
                .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?,
        );
        Ok(polyhedron_energy + self.stabilization_energy(scale, nodal_coordinates))
    }
}
