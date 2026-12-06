use crate::{
    math::{ContractSecondFourthWithFirst, Quantity, Reference, TensorRank1},
    mechanics::{
        Damping, FirstPiolaKirchhoffRateTangentStiffness, FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness, Force, Stiffness,
    },
    units::{ReciprocalLength, Volume},
};
use core::iter::Sum;

type GradientVector = TensorRank1<3, Reference, ReciprocalLength>;

#[inline]
pub(crate) fn forces<'a, F, L>(
    stresses: impl IntoIterator<Item = &'a FirstPiolaKirchhoffStress>,
    gradient_vectors: impl IntoIterator<Item = &'a L>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> F
where
    F: FromIterator<Force> + Sum,
    L: 'a,
    &'a L: IntoIterator<Item = &'a GradientVector>,
{
    stresses
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(stress, (gradient_vectors, integration_weight))| {
            gradient_vectors
                .into_iter()
                .map(|gradient_vector| (stress * gradient_vector) * integration_weight)
                .collect::<F>()
        })
        .sum()
}

#[inline]
pub(crate) fn stiffnesses<'a, M, R, L>(
    tangents: impl IntoIterator<Item = &'a FirstPiolaKirchhoffTangentStiffness>,
    gradient_vectors: impl IntoIterator<Item = &'a L>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> M
where
    M: FromIterator<R> + Sum,
    R: FromIterator<Stiffness>,
    L: 'a,
    &'a L: IntoIterator<Item = &'a GradientVector>,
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
                            tangent.contract_second_fourth_with_first(
                                gradient_vector_a,
                                gradient_vector_b,
                            ) * integration_weight
                        })
                        .collect::<R>()
                })
                .collect::<M>()
        })
        .sum()
}

#[inline]
pub(crate) fn dampings<'a, M, R, L>(
    tangents: impl IntoIterator<Item = &'a FirstPiolaKirchhoffRateTangentStiffness>,
    gradient_vectors: impl IntoIterator<Item = &'a L>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> M
where
    M: FromIterator<R> + Sum,
    R: FromIterator<Damping>,
    L: 'a,
    &'a L: IntoIterator<Item = &'a GradientVector>,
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
                            tangent.contract_second_fourth_with_first(
                                gradient_vector_a,
                                gradient_vector_b,
                            ) * integration_weight
                        })
                        .collect::<R>()
                })
                .collect::<M>()
        })
        .sum()
}
