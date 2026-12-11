use super::{add_node_neighbors, items::Items};
use core::fmt::Debug;

/// A block, or blocks combined: what a model needs to know about the blocks it is made of.
///
/// Every block made of [`Items`] is [`Elements`], and the models and pairs of blocks that
/// contain blocks are [`Elements`] when their blocks are.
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
pub trait Elements
where
    Self: Debug,
{
    fn node_neighbors(&self, neighbors: &mut [Vec<usize>]);
    /// The number of blocks, being one for a single block.
    fn number_of_blocks(&self) -> usize {
        1
    }
}

impl<T> Elements for T
where
    T: Items,
{
    fn node_neighbors(&self, neighbors: &mut [Vec<usize>]) {
        add_node_neighbors(
            (0..self.number_of_items()).map(|item| self.nodes_of(item)),
            neighbors,
        )
    }
}
