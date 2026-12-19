use crate::{
    constitutive::diffusion::Diffusive,
    math::{Quantity, Reference, TensorRank1, TensorRank2},
    units::{ReciprocalLength, Volume},
};
use core::iter::Sum;

type GradientVector<const D: usize> = TensorRank1<D, Reference, ReciprocalLength>;

/// The force that a flux puts on a node, from the gradient vector of its shape function and the
/// weight of the point.
#[inline]
pub(crate) fn force<L, const D: usize>(
    flux: &TensorRank1<D, Reference, <L as Diffusive>::Flux>,
    gradient_vector: &GradientVector<D>,
    integration_weight: Quantity<Volume>,
) -> Quantity<L>
where
    L: Diffusive,
{
    -(flux * gradient_vector) * integration_weight
}

/// The stiffness that a tangent puts between two nodes, from the gradient vectors of their shape
/// functions and the weight of the point.
#[inline]
pub(crate) fn stiffness<L, const D: usize>(
    tangent: &TensorRank2<D, Reference, Reference, <L as Diffusive>::Tangent>,
    gradient_vector_a: &GradientVector<D>,
    gradient_vector_b: &GradientVector<D>,
    integration_weight: Quantity<Volume>,
) -> Quantity<<L as Diffusive>::Stiffness>
where
    L: Diffusive,
{
    -(&(tangent * gradient_vector_b) * gradient_vector_a) * integration_weight
}

/// The forces that a flux puts on the nodes of an element, from the gradient vectors of their
/// shape functions and the weights of the points.
#[inline]
pub(crate) fn forces<'a, F, L, G, const D: usize>(
    fluxes: impl IntoIterator<Item = &'a TensorRank1<D, Reference, <L as Diffusive>::Flux>>,
    gradient_vectors: impl IntoIterator<Item = &'a G>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> F
where
    F: FromIterator<Quantity<L>> + Sum,
    L: Diffusive + 'a,
    G: 'a,
    &'a G: IntoIterator<Item = &'a GradientVector<D>>,
{
    fluxes
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(flux, (gradient_vectors, &integration_weight))| {
            gradient_vectors
                .into_iter()
                .map(|gradient_vector| force::<L, D>(flux, gradient_vector, integration_weight))
                .collect::<F>()
        })
        .sum()
}

/// The stiffnesses that a tangent puts between the nodes of an element, from the gradient vectors
/// of their shape functions and the weights of the points.
#[inline]
pub(crate) fn stiffnesses<'a, M, R, L, G, const D: usize>(
    tangents: impl IntoIterator<
        Item = &'a TensorRank2<D, Reference, Reference, <L as Diffusive>::Tangent>,
    >,
    gradient_vectors: impl IntoIterator<Item = &'a G>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> M
where
    M: FromIterator<R> + Sum,
    R: FromIterator<Quantity<<L as Diffusive>::Stiffness>>,
    L: Diffusive + 'a,
    G: 'a,
    &'a G: IntoIterator<Item = &'a GradientVector<D>>,
{
    tangents
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(tangent, (gradient_vectors, &integration_weight))| {
            gradient_vectors
                .into_iter()
                .map(|gradient_vector_a| {
                    gradient_vectors
                        .into_iter()
                        .map(|gradient_vector_b| {
                            stiffness::<L, D>(
                                tangent,
                                gradient_vector_a,
                                gradient_vector_b,
                                integration_weight,
                            )
                        })
                        .collect::<R>()
                })
                .collect::<M>()
        })
        .sum()
}
