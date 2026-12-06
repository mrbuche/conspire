use super::Block;
use crate::domain::nodal::node::{Node, diffusion::DiffusionNode};
use crate::{
    constitutive::diffusion::Diffusion,
    domain::{
        block::diffusion::DiffusionItems, diffusion::NodalFields, item::diffusion::DiffusionItem,
    },
};

impl<C, R, const D: usize> DiffusionItems<D> for Block<C, R, D>
where
    C: Diffusion<D>,
    Node<D>: DiffusionNode<C, D>,
{
    type Model = C;
    type Item = Node<D>;
    fn model(&self) -> &C {
        &self.constitutive_model
    }
    fn item(&self, item: usize) -> &Node<D> {
        &self.nodes[item]
    }
    fn with_fields<T>(
        &self,
        _item: usize,
        nodal_fields: &NodalFields<C::Balance>,
        function: impl FnOnce(&<Node<D> as DiffusionItem<C, D>>::Fields) -> T,
    ) -> T {
        function(nodal_fields)
    }
}
