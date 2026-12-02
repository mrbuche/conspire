use crate::math::Quantity;
use crate::{
    constitutive::{ConstitutiveError, solid::hyperelastic::Hyperelastic},
    domain::block::element::solid::hyperelastic::HyperelasticElement,
    math::{Tensor, TensorArray},
    mechanics::DeformationGradient,
    units::Energy,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{SolidElement, elastic::ElasticVirtualElement},
    },
};

pub trait HyperelasticVirtualElement<C>
where
    C: Hyperelastic,
    Self: ElasticVirtualElement<C> + HyperelasticElement<C>,
{
}

impl<T, C> HyperelasticVirtualElement<C> for T
where
    C: Hyperelastic,
    T: ElasticVirtualElement<C> + HyperelasticElement<C>,
{
}

impl<C> HyperelasticElement<C> for Element
where
    C: Hyperelastic,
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
        let scale = self.stabilization_scale(
            constitutive_model
                .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?,
        );
        Ok(polyhedron_energy + self.stabilization_energy(scale, nodal_coordinates))
    }
}
