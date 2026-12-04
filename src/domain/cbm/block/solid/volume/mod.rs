use super::Block;
use crate::{cbm::node::Node, domain::block::lumped::VolumeItems};

impl<C, R> VolumeItems for Block<C, R> {
    type Item = Node;
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
}
