use crate::{
    constitutive::solid::elastic_hyperviscous::ElasticHyperviscous,
    domain::item::solid::{elastic_hyperviscous::ElasticHyperviscousItem, integration::integrate},
    math::{Quantity, Tensor, TensorArray},
    mechanics::{DeformationGradient, DeformationGradientRate},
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
        let damping_scale = self.stabilization_damping_scale(
            constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?,
        );
        Ok(
            polyhedron_dissipation
                + self.stabilization_dissipation(damping_scale, nodal_velocities),
        )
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
        let damping_scale = self.stabilization_damping_scale(
            constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?,
        );
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        let stabilization_power = self
            .stabilization_forces(scale, nodal_coordinates)
            .into_iter()
            .zip(nodal_velocities)
            .map(|(force, velocity)| force * velocity)
            .sum::<Quantity<Power>>();
        Ok(polyhedron_potential
            + self.stabilization_dissipation(damping_scale, nodal_velocities)
            + stabilization_power)
    }
}
