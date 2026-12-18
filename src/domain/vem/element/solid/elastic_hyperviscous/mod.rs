use crate::{
    constitutive::solid::elastic_hyperviscous::ElasticHyperviscous,
    domain::item::solid::{elastic_hyperviscous::ElasticHyperviscousItem, integration::integrate},
    math::{Quantity, Tensor},
    units::Power,
    vem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, VirtualElement,
        VirtualElementError,
        solid::{SolidItem, viscoelastic::ViscoelasticVirtualElement},
    },
};

pub trait ElasticHyperviscousVirtualElement<C>
where
    C: ElasticHyperviscous,
    Self: ViscoelasticVirtualElement<C> + ElasticHyperviscousItem<C>,
{
}

impl<T, C> ElasticHyperviscousVirtualElement<C> for T
where
    C: ElasticHyperviscous,
    T: ViscoelasticVirtualElement<C> + ElasticHyperviscousItem<C>,
{
}

impl<C> ElasticHyperviscousItem<C> for Element
where
    C: ElasticHyperviscous,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<Quantity<Power>, VirtualElementError> {
        let polyhedron_dissipation: Quantity<Power> = integrate(
            self.deformation_gradients(nodal_coordinates)
                .iter()
                .zip(
                    self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                        .iter(),
                )
                .map(|(deformation_gradient, deformation_gradient_rate)| {
                    constitutive_model
                        .viscous_dissipation(deformation_gradient, deformation_gradient_rate)
                }),
            self.integration_weights(),
        )?;
        Ok(polyhedron_dissipation)
    }
    fn dissipation_potential(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<Quantity<Power>, VirtualElementError> {
        let polyhedron_potential: Quantity<Power> = integrate(
            self.deformation_gradients(nodal_coordinates)
                .iter()
                .zip(
                    self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                        .iter(),
                )
                .map(|(deformation_gradient, deformation_gradient_rate)| {
                    constitutive_model
                        .dissipation_potential(deformation_gradient, deformation_gradient_rate)
                }),
            self.integration_weights(),
        )?;
        Ok(polyhedron_potential)
    }
}
