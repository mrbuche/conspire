#[cfg(test)]
mod test;

use super::super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, hyperviscoelastic::Hyperviscoelastic},
    },
    domain::{
        NodalCoordinates,
        item::solid::{SolidItem, hyperviscoelastic::HyperviscoelasticItem},
    },
    math::Quantity,
    units::Energy,
};

impl<C> HyperviscoelasticItem<PlaneStrain<C>> for Node<2>
where
    C: Hyperviscoelastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> Result<Quantity<Energy>, ConstitutiveError> {
        Ok(constitutive_model
            .helmholtz_free_energy_density(&self.deformation_gradients(nodal_coordinates))?
            * self.volume)
    }
}
