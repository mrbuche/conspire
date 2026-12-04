use crate::{
    constitutive::solid::hyperelastic_plastic::HyperelasticPlastic,
    domain::item::solid::{elastic_plastic::ElasticPlasticItem, plastic::PlasticStateVariables},
    math::Quantity,
    units::Energy,
};

pub trait HyperelasticPlasticItem<C, const G: usize>
where
    C: HyperelasticPlastic,
    Self: ElasticPlasticItem<C, G>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        state_variables: &PlasticStateVariables<G>,
    ) -> Result<Quantity<Energy>, Self::Error>;
}
