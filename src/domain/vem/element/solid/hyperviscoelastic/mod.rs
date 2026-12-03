use crate::{
    constitutive::{ConstitutiveError, solid::hyperviscoelastic::Hyperviscoelastic},
    domain::block::element::solid::hyperviscoelastic::HyperviscoelasticElement,
    math::{Quantity, Tensor, TensorArray},
    mechanics::{DeformationGradient, DeformationGradientRate},
    units::Energy,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{SolidElement, elastic_hyperviscous::ElasticHyperviscousVirtualElement},
    },
};

pub trait HyperviscoelasticVirtualElement<C>
where
    C: Hyperviscoelastic,
    Self: ElasticHyperviscousVirtualElement<C> + HyperviscoelasticElement<C>,
{
}

impl<T, C> HyperviscoelasticVirtualElement<C> for T
where
    C: Hyperviscoelastic,
    T: ElasticHyperviscousVirtualElement<C> + HyperviscoelasticElement<C>,
{
}

impl<C> HyperviscoelasticElement<C> for Element
where
    C: Hyperviscoelastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Result<Quantity<Energy>, VirtualElementError> {
        let polyhedron_energy = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(self.integration_weights())
            .map(|(deformation_gradient, integration_weight)| {
                Ok::<_, ConstitutiveError>(
                    constitutive_model.helmholtz_free_energy_density(deformation_gradient)?
                        * integration_weight,
                )
            })
            .sum::<Result<Quantity<Energy>, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientRate::zero(),
            )?);
        Ok(polyhedron_energy + self.stabilization_energy(scale, nodal_coordinates))
    }
}
