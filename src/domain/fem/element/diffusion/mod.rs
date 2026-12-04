use crate::domain::error::element::AtPoints;
use crate::domain::item::diffusion::projection::{forces, stiffnesses};

pub use crate::domain::item::diffusion::DiffusionItem;
use crate::{
    constitutive::{
        ConstitutiveError,
        diffusion::{Diffusion, DiffusionFluxes, DiffusionTangents, Diffusive},
    },
    fem::element::{Element, FiniteElement, FiniteElementError},
    math::{Quantity, Reference, Tensor, TensorList, TensorRank1List},
    units::{ReciprocalLength, UnitMul},
};

pub type ElementNodalFields<L, const D: usize> = TensorList<Quantity<<L as Diffusive>::Field>, D>;
pub type ElementNodalForces<L, const D: usize> = TensorList<Quantity<L>, D>;
pub type ElementNodalStiffnesses<L, const D: usize> =
    TensorList<TensorList<Quantity<<L as Diffusive>::Stiffness>, D>, D>;
pub type ElementGradients<L, const G: usize> =
    TensorRank1List<3, Reference, G, <L as Diffusive>::Gradient>;

pub trait DiffusiveFiniteElement<L, const G: usize, const M: usize, const N: usize, const P: usize>
where
    L: Diffusive,
    Self: FiniteElement<G, M, N, P>,
{
    fn gradients(&self, nodal_fields: &ElementNodalFields<L, N>) -> ElementGradients<L, G>;
}

impl<L, const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    DiffusiveFiniteElement<L, G, M, N, P> for Element<3, G, N, O>
where
    L: Diffusive,
    ReciprocalLength: UnitMul<L::Field, Output = L::Gradient>,
    Self: FiniteElement<G, M, N, P>,
{
    fn gradients(&self, nodal_fields: &ElementNodalFields<L, N>) -> ElementGradients<L, G> {
        self.gradient_vectors()
            .iter()
            .map(|gradient_vectors| {
                nodal_fields
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_field, gradient_vector)| gradient_vector * nodal_field)
                    .sum()
            })
            .collect()
    }
}

pub trait DiffusionFiniteElement<C, const G: usize, const M: usize, const N: usize, const P: usize>
where
    C: Diffusion,
    Self: DiffusiveFiniteElement<C::Balance, G, M, N, P>
        + DiffusionItem<
            C,
            Fields = ElementNodalFields<C::Balance, N>,
            Forces = ElementNodalForces<C::Balance, N>,
            Stiffnesses = ElementNodalStiffnesses<C::Balance, N>,
            Error = FiniteElementError,
        >,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize>
    DiffusionFiniteElement<C, G, M, N, P> for T
where
    C: Diffusion,
    T: DiffusiveFiniteElement<C::Balance, G, M, N, P>
        + DiffusionItem<
            C,
            Fields = ElementNodalFields<C::Balance, N>,
            Forces = ElementNodalForces<C::Balance, N>,
            Stiffnesses = ElementNodalStiffnesses<C::Balance, N>,
            Error = FiniteElementError,
        >,
{
}

impl<C, const G: usize, const N: usize, const O: usize> DiffusionItem<C> for Element<3, G, N, O>
where
    C: Diffusion,
    Self: DiffusiveFiniteElement<C::Balance, G, 3, N, N>,
{
    type Fields = ElementNodalFields<C::Balance, N>;
    type Forces = ElementNodalForces<C::Balance, N>;
    type Stiffnesses = ElementNodalStiffnesses<C::Balance, N>;
    type Error = FiniteElementError;
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &ElementNodalFields<C::Balance, N>,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, FiniteElementError> {
        self.gradients(nodal_fields)
            .iter()
            .zip(self.integration_weights())
            .map(|(gradient, integration_weight)| {
                Ok::<_, ConstitutiveError>(
                    constitutive_model.potential(gradient)? * integration_weight,
                )
            })
            .sum_at_points()
            .map_err(Into::into)
    }
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &ElementNodalFields<C::Balance, N>,
    ) -> Result<ElementNodalForces<C::Balance, N>, FiniteElementError> {
        let fluxes = self
            .gradients(nodal_fields)
            .iter()
            .map(|gradient| constitutive_model.flux(gradient))
            .collect_at_points::<DiffusionFluxes<C, G>>()?;
        Ok(forces::<_, C::Balance, _>(
            &fluxes,
            self.gradient_vectors(),
            self.integration_weights(),
        ))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &ElementNodalFields<C::Balance, N>,
    ) -> Result<ElementNodalStiffnesses<C::Balance, N>, FiniteElementError> {
        let tangents = self
            .gradients(nodal_fields)
            .iter()
            .map(|gradient| constitutive_model.tangent(gradient))
            .collect_at_points::<DiffusionTangents<C, G>>()?;
        Ok(stiffnesses::<_, _, C::Balance, _>(
            &tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        ))
    }
}
