use crate::{
    constitutive::solid::hyperelastic_viscoplastic::HyperelasticViscoplastic,
    domain::item::solid::{
        elastic_viscoplastic::ElasticViscoplasticItem, viscoplastic::ViscoplasticStateVariables,
    },
    math::{Differentiable, Quantity, Tensor},
    units::Energy,
};

pub trait HyperelasticViscoplasticItem<C, const G: usize, Y>
where
    C: HyperelasticViscoplastic<Y>,
    Self: ElasticViscoplasticItem<C, G, Y>,
    Y: Differentiable + Tensor,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        state_variables: &ViscoplasticStateVariables<G, Y>,
    ) -> Result<Quantity<Energy>, Self::Error>;
}
