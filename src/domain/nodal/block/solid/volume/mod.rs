use super::Block;
use crate::domain::{block::lumped::VolumeItems, nodal::node::Node};

impl<C, R> VolumeItems for Block<C, R> {
    type Item = Node;
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
}
