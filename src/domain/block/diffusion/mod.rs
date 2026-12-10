use crate::{
    constitutive::diffusion::Diffusion,
    domain::{
        ElementModelError, ItemError, Locate, block::Items, diffusion::NodalFields,
        item::diffusion::DiffusionItem,
    },
};
use core::any::type_name;

/// What a block says about the diffusive elements it holds, from which its diffusive assembly
/// is derived.
///
/// An item is an element, or whatever else is a [`DiffusionItem`] of a set of nodes. The law
/// is written once for every [`DiffusionItems`], not once for each method of discretization: a
/// block names its constitutive model and its items, and how the fields of an item are gathered
/// from the fields of the nodes.
pub trait DiffusionItems<const D: usize>
where
    Self: Items,
{
    /// The constitutive model of the block.
    type Model: Diffusion<D>;
    /// The element that is an item of the block.
    type Item: DiffusionItem<Self::Model, D>;
    /// The constitutive model of the block.
    fn model(&self) -> &Self::Model;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
    /// Calls the function with the fields of an item.
    fn with_fields<T>(
        &self,
        item: usize,
        nodal_fields: &NodalFields<<Self::Model as Diffusion<D>>::Balance>,
        function: impl FnOnce(&<Self::Item as DiffusionItem<Self::Model, D>>::Fields) -> T,
    ) -> T;
    /// The stiffnesses of an item.
    fn stiffnesses_of(
        &self,
        item: usize,
        nodal_fields: &NodalFields<<Self::Model as Diffusion<D>>::Balance>,
    ) -> Result<<Self::Item as DiffusionItem<Self::Model, D>>::Stiffnesses, ElementModelError>
    where
        <Self::Item as DiffusionItem<Self::Model, D>>::Error: Locate,
    {
        self.with_fields(item, nodal_fields, |fields| {
            self.item(item).nodal_stiffnesses(self.model(), fields)
        })
        .map_err(|error| ElementModelError::new(type_name::<Self>(), ItemError::new(item, error)))
    }
}
