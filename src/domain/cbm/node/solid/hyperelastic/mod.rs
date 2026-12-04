use super::{super::Node, SolidItem};
use crate::{
    constitutive::{ConstitutiveError, solid::hyperelastic::Hyperelastic},
    domain::NodalCoordinates,
    math::Quantity,
    units::Energy,
};

pub use crate::domain::item::solid::hyperelastic::HyperelasticItem;

impl<C> HyperelasticItem<C> for Node
where
    C: Hyperelastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Quantity<Energy>, ConstitutiveError> {
        Ok(constitutive_model
            .helmholtz_free_energy_density(&self.deformation_gradients(nodal_coordinates))?
            * self.volume)
    }
}
