use crate::{constitutive::solid::elastic::Elastic, domain::item::solid::SolidItem};

pub trait ElasticItem<C>
where
    C: Elastic,
    Self: SolidItem,
{
    type Forces;
    type Stiffnesses;
    type Error;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
    ) -> Result<Self::Forces, Self::Error>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
    ) -> Result<Self::Stiffnesses, Self::Error>;
}
