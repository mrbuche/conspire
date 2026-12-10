#[cfg(test)]
mod test;

use core::ops::Index;

use crate::domain::{
    NodalReferenceCoordinates,
    block::Items,
    item::lumped::{LumpedItem, VolumeItem},
};

/// What a block says about where its items lump their values, and how the reference coordinates
/// of an item are gathered.
///
/// The items of a block contribute to nodes. A lumped value goes to the nodes of the item, or, for
/// an item that is a node and stands for itself, to that node alone, which is why these are not
/// always the nodes of [`Items`].
pub trait ReferenceItems<const D: usize>
where
    Self: Items,
{
    /// The reference coordinates of an item, as its element holds them.
    type Coordinates;
    /// Calls the function with the reference coordinates of an item.
    fn with_reference_coordinates<T>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        function: impl FnOnce(&Self::Coordinates) -> T,
    ) -> T;
    /// The nodes that the lumped values of an item go to, in the order of its values.
    fn lumped_nodes_of(&self, item: usize) -> impl AsRef<[usize]>;
}

/// What a block says about the property per volume that its items lump, the density or the
/// heat capacity named by `Q`, from which its lumped masses or heat capacities are derived.
pub trait LumpedItems<Q, const D: usize>
where
    Self: ReferenceItems<D>,
{
    /// What an item lumps at a node, a mass or a heat capacity.
    type Lump: Copy;
    /// The element that is an item of the block.
    type Item: LumpedItem<Q, Coordinates = Self::Coordinates, Lumped: Index<usize, Output = Self::Lump>>;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
    /// The property of an item, as its element is given it.
    fn properties_of(&self, item: usize) -> <Self::Item as LumpedItem<Q>>::Properties;
    /// What an item lumps at each of its nodes, which bounds a stable time step when it is
    /// stiff across them.
    ///
    /// By default, what its element lumps. A block whose items lump elsewhere than they are stiff
    /// across, as a node does at itself while it is stiff across its neighbors, says what each
    /// of the nodes of the item has of it.
    fn lumps_of(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
    ) -> Vec<Self::Lump> {
        let lumped = self.with_reference_coordinates(item, reference_coordinates, |coordinates| {
            self.item(item)
                .nodal_lumped(&self.properties_of(item), coordinates)
        });
        (0..self.lumped_nodes_of(item).as_ref().len())
            .map(|local| lumped[local])
            .collect()
    }
}

/// What a block says about the volume that its items share among their nodes.
pub trait VolumeItems<const D: usize>
where
    Self: ReferenceItems<D>,
{
    /// The element that is an item of the block.
    type Item: VolumeItem<D, Coordinates = Self::Coordinates>;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
}
