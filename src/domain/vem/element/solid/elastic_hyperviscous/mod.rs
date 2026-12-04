use crate::{
    constitutive::{ConstitutiveError, solid::elastic_hyperviscous::ElasticHyperviscous},
    domain::item::solid::elastic_hyperviscous::ElasticHyperviscousItem,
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
        let polyhedron_dissipation = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(
                |(deformation_gradient, (deformation_gradient_rate, integration_weight))| {
                    Ok::<_, ConstitutiveError>(
                        constitutive_model
                            .viscous_dissipation(deformation_gradient, deformation_gradient_rate)?
                            * integration_weight,
                    )
                },
            )
            .sum::<Result<Quantity<Power>, _>>()?;
        Ok(polyhedron_dissipation)
    }
    fn dissipation_potential(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Result<Quantity<Power>, VirtualElementError> {
        let polyhedron_potential = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(
                |(deformation_gradient, (deformation_gradient_rate, integration_weight))| {
                    Ok::<_, ConstitutiveError>(
                        constitutive_model.dissipation_potential(
                            deformation_gradient,
                            deformation_gradient_rate,
                        )? * integration_weight,
                    )
                },
            )
            .sum::<Result<Quantity<Power>, _>>()?;
        Ok(polyhedron_potential)
    }
}
