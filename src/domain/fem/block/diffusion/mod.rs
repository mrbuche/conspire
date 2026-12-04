use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    domain::{
        block::diffusion::DiffusionItems, diffusion::NodalFields,
        element::diffusion::DiffusionElement,
    },
    fem::{
        block::Block,
        element::diffusion::{
            DiffusionFiniteElement, DiffusiveFiniteElement, ElementGradients, ElementNodalFields,
        },
    },
};

pub trait DiffusiveElements<L, C, F, const G: usize, const M: usize, const N: usize, const P: usize>
where
    L: Diffusive,
    F: DiffusiveFiniteElement<L, G, M, N, P>,
{
    fn nodal_fields_element(
        &self,
        element_connectivity: &[usize; N],
        nodal_fields: &NodalFields<L>,
    ) -> ElementNodalFields<L, N>;
    fn gradients(&self, nodal_fields: &NodalFields<L>) -> Vec<ElementGradients<L, G>>;
}

impl<L, C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H>
    DiffusiveElements<L, C, F, G, M, N, P> for Block<C, F, G, M, N, P, R, H>
where
    L: Diffusive,
    F: DiffusiveFiniteElement<L, G, M, N, P>,
{
    fn nodal_fields_element(
        &self,
        element_connectivity: &[usize; N],
        nodal_fields: &NodalFields<L>,
    ) -> ElementNodalFields<L, N> {
        element_connectivity
            .iter()
            .map(|&node| nodal_fields[node])
            .collect()
    }
    fn gradients(&self, nodal_fields: &NodalFields<L>) -> Vec<ElementGradients<L, G>> {
        self.elements()
            .iter()
            .zip(self.connectivity())
            .map(|(element, element_connectivity)| {
                element.gradients(&self.nodal_fields_element(element_connectivity, nodal_fields))
            })
            .collect()
    }
}

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H> DiffusionItems
    for Block<C, F, G, M, N, P, R, H>
where
    C: Diffusion,
    F: DiffusionFiniteElement<C, G, M, N, P>,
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
        function(
            &self.nodal_fields_element(&self.connectivity().iter().as_slice()[item], nodal_fields),
        )
    }
}
