use crate::{
    constitutive::solid::hyperelastic_plastic::HyperelasticPlastic,
    domain::{
        AtItems, ElementModelError, Locate, Model, NodalCoordinates,
        block::solid::{SolidItems, plastic::PlasticStateVariablesField},
        element::solid::{
            elastic_plastic::ElasticPlasticElement,
            hyperelastic_plastic::HyperelasticPlasticElement,
        },
        solid::elastic_plastic::ElasticPlasticElements,
    },
    math::Quantity,
    units::Energy,
};
use core::any::type_name;

pub trait HyperelasticPlasticElements<S, const D: usize>
where
    Self: ElasticPlasticElements<S, D>,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Quantity<Energy>, ElementModelError>;
}

impl<B, const G: usize> HyperelasticPlasticElements<PlasticStateVariablesField<G>, 3> for B
where
    B: SolidItems + ElasticPlasticElements<PlasticStateVariablesField<G>, 3>,
    B::Model: HyperelasticPlastic,
    B::Item: HyperelasticPlasticElement<B::Model, G>,
    <B::Item as ElasticPlasticElement<B::Model, G>>::Error: Locate,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
        state_variables: &PlasticStateVariablesField<G>,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        (0..self.number_of_items())
            .map(|item| {
                self.with_coordinates(item, nodal_coordinates, |coordinates| {
                    self.item(item).helmholtz_free_energy(
                        self.model(),
                        coordinates,
                        &state_variables[item],
                    )
                })
            })
            .sum_at_items()
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
}

impl<B, S, const D: usize> HyperelasticPlasticElements<S, D> for Model<B, D>
where
    B: HyperelasticPlasticElements<S, D>,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        self.blocks
            .helmholtz_free_energy(nodal_coordinates, state_variables)
    }
}
