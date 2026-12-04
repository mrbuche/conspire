use crate::{
    constitutive::solid::elastic_hyperviscous::ElasticHyperviscous,
    domain::item::solid::viscoelastic::ViscoelasticItem, math::Quantity, units::Power,
};

pub trait ElasticHyperviscousItem<C>
where
    C: ElasticHyperviscous,
    Self: ViscoelasticItem<C>,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Quantity<Power>, Self::Error>;
    fn dissipation_potential(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Quantity<Power>, Self::Error>;
}
