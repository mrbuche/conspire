use crate::{
    constitutive::diffusion::Diffusive,
    math::{Quantity, Reference, TensorRank1, TensorRank2},
    units::{ReciprocalLength, Volume},
};
use core::iter::Sum;

type GradientVector = TensorRank1<3, Reference, ReciprocalLength>;

#[inline]
pub(crate) fn forces<'a, F, L, G>(
    fluxes: impl IntoIterator<Item = &'a TensorRank1<3, Reference, <L as Diffusive>::Flux>>,
    gradient_vectors: impl IntoIterator<Item = &'a G>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> F
where
    F: FromIterator<Quantity<L>> + Sum,
    L: Diffusive + 'a,
    G: 'a,
    &'a G: IntoIterator<Item = &'a GradientVector>,
{
    fluxes
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(flux, (gradient_vectors, integration_weight))| {
            gradient_vectors
                .into_iter()
                .map(|gradient_vector| -(flux * gradient_vector) * integration_weight)
                .collect::<F>()
        })
        .sum()
}

#[inline]
pub(crate) fn stiffnesses<'a, M, R, L, G>(
    tangents: impl IntoIterator<
        Item = &'a TensorRank2<3, Reference, Reference, <L as Diffusive>::Tangent>,
    >,
    gradient_vectors: impl IntoIterator<Item = &'a G>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> M
where
    M: FromIterator<R> + Sum,
    R: FromIterator<Quantity<<L as Diffusive>::Stiffness>>,
    L: Diffusive + 'a,
    G: 'a,
    &'a G: IntoIterator<Item = &'a GradientVector>,
{
    tangents
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(tangent, (gradient_vectors, integration_weight))| {
            gradient_vectors
                .into_iter()
                .map(|gradient_vector_a| {
                    gradient_vectors
                        .into_iter()
                        .map(|gradient_vector_b| {
                            -(&(tangent * gradient_vector_b) * gradient_vector_a)
                                * integration_weight
                        })
                        .collect::<R>()
                })
                .collect::<M>()
        })
        .sum()
}
