use crate::{
    constitutive::solid::hyperviscoelastic::Hyperviscoelastic,
    domain::item::solid::elastic_hyperviscous::ElasticHyperviscousItem, math::Quantity,
    units::Energy,
};

pub trait HyperviscoelasticItem<C>
where
    C: Hyperviscoelastic,
    Self: ElasticHyperviscousItem<C>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
    ) -> Result<Quantity<Energy>, Self::Error>;
}
