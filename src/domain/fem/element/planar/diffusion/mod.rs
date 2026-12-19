use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    domain::item::diffusion::DiffusionItem,
    fem::element::{
        Element, FiniteElement,
        diffusion::{DiffusiveFiniteElement, ElementGradients, ElementNodalFields},
        planar::Planar,
    },
    math::Quantity,
};

impl<L, const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    DiffusiveFiniteElement<L, G, M, N, P, 2> for Planar<G, N, O>
where
    L: Diffusive,
    Element<2, G, N, O>: DiffusiveFiniteElement<L, G, M, N, P, 2>,
    Self: FiniteElement<G, M, N, P>,
{
    fn gradients(&self, nodal_fields: &ElementNodalFields<L, N>) -> ElementGradients<L, G, 2> {
        self.element.gradients(nodal_fields)
    }
}

impl<C, const G: usize, const N: usize, const O: usize> DiffusionItem<C, 2> for Planar<G, N, O>
where
    C: Diffusion<2>,
    Element<2, G, N, O>: DiffusionItem<C, 2>,
{
    type Fields = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Fields;
    type Forces = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Forces;
    type Stiffnesses = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Stiffnesses;
    type Error = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Error;
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, Self::Error> {
        self.element.potential(constitutive_model, nodal_fields)
    }
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Forces, Self::Error> {
        self.element.nodal_forces(constitutive_model, nodal_fields)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Stiffnesses, Self::Error> {
        self.element
            .nodal_stiffnesses(constitutive_model, nodal_fields)
    }
}
