use crate::{
    constitutive::solid::hyperelastic::Hyperelastic, domain::item::solid::elastic::ElasticItem,
    math::Quantity, units::Energy,
};

pub trait HyperelasticItem<C>
where
    C: Hyperelastic,
    Self: ElasticItem<C>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
    ) -> Result<Quantity<Energy>, Self::Error>;
}
