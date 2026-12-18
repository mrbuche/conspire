use crate::{
    constitutive::solid::hyperviscoelastic::Hyperviscoelastic,
    domain::item::solid::{hyperviscoelastic::HyperviscoelasticItem, integration::integrate},
    math::{Quantity, Tensor, TensorArray},
    mechanics::{DeformationGradient, DeformationGradientRate},
    units::Energy,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{SolidItem, elastic_hyperviscous::ElasticHyperviscousVirtualElement},
    },
};

pub trait HyperviscoelasticVirtualElement<C>
where
    C: Hyperviscoelastic,
    Self: ElasticHyperviscousVirtualElement<C> + HyperviscoelasticItem<C>,
{
}

impl<T, C> HyperviscoelasticVirtualElement<C> for T
where
    C: Hyperviscoelastic,
    T: ElasticHyperviscousVirtualElement<C> + HyperviscoelasticItem<C>,
{
}

impl<C> HyperviscoelasticItem<C> for Element
where
    C: Hyperviscoelastic,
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
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        Ok(polyhedron_energy + self.stabilization_energy(scale, nodal_coordinates))
    }
}
