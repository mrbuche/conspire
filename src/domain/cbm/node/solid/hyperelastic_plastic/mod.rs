use super::{super::Node, SolidItem};
use crate::{
    constitutive::{ConstitutiveError, solid::hyperelastic_plastic::HyperelasticPlastic},
    domain::{NodalCoordinates, item::solid::plastic::PlasticStateVariables},
    math::Quantity,
    units::Energy,
};

pub use crate::domain::item::solid::hyperelastic_plastic::HyperelasticPlasticItem;

impl<C> HyperelasticPlasticItem<C, 1> for Node
where
    C: HyperelasticPlastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
        state_variables: &PlasticStateVariables<1>,
    ) -> Result<Quantity<Energy>, ConstitutiveError> {
        Ok(constitutive_model.helmholtz_free_energy_density(
            &self.deformation_gradients(nodal_coordinates),
            &state_variables[0].0,
        )? * self.volume)
    }
}
