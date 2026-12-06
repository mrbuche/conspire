use super::Block;
use crate::domain::nodal::node::{Node, diffusion::DiffusionNode};
use crate::{
    constitutive::diffusion::Diffusion,
    domain::{
        block::diffusion::DiffusionItems, diffusion::NodalFields, item::diffusion::DiffusionItem,
    },
};

impl<C, R> DiffusionItems for Block<C, R>
where
    C: Diffusion,
    Node: DiffusionNode<C>,
{
    type Model = C;
    type Item = Node;
    fn model(&self) -> &C {
        &self.constitutive_model
    }
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
    fn with_fields<T>(
        &self,
        _item: usize,
        nodal_fields: &NodalFields<C::Balance>,
        function: impl FnOnce(&<Node as DiffusionItem<C>>::Fields) -> T,
    ) -> T {
        function(nodal_fields)
    }
}
