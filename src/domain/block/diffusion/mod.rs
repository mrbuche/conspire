use crate::{
    constitutive::diffusion::Diffusion,
    domain::{block::Items, diffusion::NodalFields, element::diffusion::DiffusionElement},
};

/// What a block says about the diffusive elements it holds, from which its diffusive assembly
/// is derived.
///
/// An item is an element, or whatever else is a [`DiffusionElement`] of a set of nodes. The law
/// is written once for every [`DiffusionItems`], not once for each method of discretization: a
/// block names its constitutive model and its items, and how the fields of an item are gathered
/// from the fields of the nodes.
pub trait DiffusionItems
where
    Self: Items,
{
    /// The constitutive model of the block.
    type Model: Diffusion;
    /// The element that is an item of the block.
    type Item: DiffusionElement<Self::Model>;
    /// The constitutive model of the block.
    fn model(&self) -> &Self::Model;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
    /// Calls the function with the fields of an item.
    fn with_fields<T>(
        &self,
        item: usize,
        nodal_fields: &NodalFields<<Self::Model as Diffusion>::Balance>,
        function: impl FnOnce(&<Self::Item as DiffusionElement<Self::Model>>::Fields) -> T,
    ) -> T;
}
