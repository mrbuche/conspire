#[cfg(test)]
mod test;

use crate::domain::{
    NodalReferenceCoordinates,
    block::Items,
    element::lumped::{LumpedElement, VolumeElement},
};

/// What a block says about where its items lump their values, and how the reference coordinates
/// of an item are gathered.
///
/// The items of a block contribute to nodes. A lumped value goes to the nodes of the item, or, for
/// an item that is a node and stands for itself, to that node alone, which is why these are not
/// always the nodes of [`Items`].
pub trait ReferenceItems
where
    Self: Items,
{
    /// The reference coordinates of an item, as its element holds them.
    type Coordinates;
    /// Calls the function with the reference coordinates of an item.
    fn with_reference_coordinates<T>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        function: impl FnOnce(&Self::Coordinates) -> T,
    ) -> T;
    /// The nodes that the lumped values of an item go to, in the order of its values.
    fn lumped_nodes_of(&self, item: usize) -> impl AsRef<[usize]>;
}

/// What a block says about the property per volume that its items lump, the density or the
/// heat capacity named by `Q`, from which its lumped masses or heat capacities are derived.
pub trait LumpedItems<Q>
where
    Self: ReferenceItems,
{
    /// The element that is an item of the block.
    type Item: LumpedElement<Q, Coordinates = Self::Coordinates>;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
    /// The property of an item, as its element is given it.
    fn properties_of(&self, item: usize) -> <Self::Item as LumpedElement<Q>>::Properties;
}

/// What a block says about the volume that its items share among their nodes.
pub trait VolumeItems
where
    Self: ReferenceItems,
{
    /// The element that is an item of the block.
    type Item: VolumeElement<Coordinates = Self::Coordinates>;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
}
