use super::Block;
use crate::domain::{block::lumped::VolumeItems, nodal::node::Node};

impl<C, R, const D: usize> VolumeItems<D> for Block<C, R, D> {
    type Item = Node<D>;
    fn item(&self, item: usize) -> &Node<D> {
        &self.nodes[item]
    }
}
