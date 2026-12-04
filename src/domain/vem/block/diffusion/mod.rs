use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    domain::{
        block::diffusion::DiffusionItems, diffusion::NodalFields,
        element::diffusion::DiffusionElement,
    },
    vem::{block::Block, element::diffusion::DiffusionVirtualElement},
};

impl<C, F, R> Block<C, F, R> {
    pub(crate) fn element_fields<L>(
        nodes: &[usize],
        nodal_fields: &NodalFields<L>,
    ) -> NodalFields<L>
    where
        L: Diffusive,
    {
        nodes.iter().map(|&node| nodal_fields[node]).collect()
    }
}

impl<C, F, R> DiffusionItems for Block<C, F, R>
where
    C: Diffusion,
    F: DiffusionVirtualElement<C>,
{
    type Model = C;
    type Item = F;
    fn model(&self) -> &C {
        self.constitutive_model()
    }
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn with_fields<T>(
        &self,
        item: usize,
        nodal_fields: &NodalFields<C::Balance>,
        function: impl FnOnce(&<F as DiffusionElement<C>>::Fields) -> T,
    ) -> T {
        function(&Self::element_fields::<C::Balance>(
            &self.elements_nodes()[item],
            nodal_fields,
        ))
    }
}
