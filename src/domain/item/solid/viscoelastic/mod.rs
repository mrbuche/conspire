use crate::{constitutive::solid::viscoelastic::Viscoelastic, domain::item::solid::SolidItem};

pub trait ViscoelasticItem<C>
where
    C: Viscoelastic,
    Self: SolidItem,
{
    type Forces;
    type Stiffnesses;
    type Dampings;
    type Error;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Self::Forces, Self::Error>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Self::Stiffnesses, Self::Error>;
    fn nodal_dampings(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Self::Dampings, Self::Error>;
}
