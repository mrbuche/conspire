#[cfg(test)]
mod test;

use super::super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        fluid::hyperviscous::Hyperviscous,
        solid::{PlaneStrain, elastic_hyperviscous::ElasticHyperviscous},
    },
    domain::{
        NodalCoordinates, NodalVelocities,
        item::solid::{SolidItem, elastic_hyperviscous::ElasticHyperviscousItem},
    },
    math::Quantity,
    units::Power,
};

impl<C> ElasticHyperviscousItem<PlaneStrain<C>> for Node<2>
where
    C: ElasticHyperviscous,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Quantity<Power>, ConstitutiveError> {
        Ok(constitutive_model.viscous_dissipation(
            &self.deformation_gradients(nodal_coordinates),
            &self.deformation_gradient_rates(nodal_coordinates, nodal_velocities),
        )? * self.volume)
    }
    fn dissipation_potential(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Quantity<Power>, ConstitutiveError> {
        Ok(constitutive_model.dissipation_potential(
            &self.deformation_gradients(nodal_coordinates),
            &self.deformation_gradient_rates(nodal_coordinates, nodal_velocities),
        )? * self.volume)
    }
}
