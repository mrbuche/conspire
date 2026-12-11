use core::fmt::Debug;

/// The structure of a block: the items it is made of, and the nodes of each.
///
/// An item is an element, or whatever else contributes to a set of nodes. The traits that
/// assemble over the items extend this one with their kernels.
#[cfg_attr(
    not(any(
        feature = "cbm",
        feature = "fem",
        feature = "qmm",
        feature = "sph",
        feature = "vem"
    )),
    allow(dead_code)
)]
pub trait Items
where
    Self: Debug,
{
    /// The number of items.
    fn number_of_items(&self) -> usize;
    /// The nodes of an item.
    fn nodes_of(&self, item: usize) -> &[usize];
}
