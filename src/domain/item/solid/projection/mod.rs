#[cfg(test)]
mod test;

use crate::{
    math::{
        ContractSecondFourthWithFirst, Current, Quantity, Reference, Tensor, TensorArray,
        TensorRank1, TensorRank2, TensorRank4,
    },
    mechanics::{
        FirstPiolaKirchhoffRateTangentStiffness, FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness,
    },
    units::{Force, ForcePerLength, ForcePerVelocity, ReciprocalLength, Volume},
};
use core::{iter::Sum, ops::Mul};

/// The gradient vector of a shape function in the first `D` dimensions of space.
type GradientVector<const D: usize> = TensorRank1<D, Reference, ReciprocalLength>;

/// The tangent restricted to its first `D` dimensions of space, which is all of it for three.
///
/// A model is in three dimensions, whatever the dimension of the element it is used in, so that a
/// tangent, a stress, and a deformation gradient have three dimensions as well. What an element
/// of fewer dimensions takes from them is their part in the dimensions that it has.
pub(crate) fn restrict<const D: usize, U>(
    tangent: &TensorRank4<3, Current, Reference, Current, Reference, U>,
) -> TensorRank4<D, Current, Reference, Current, Reference, U> {
    let mut restricted = TensorRank4::zero();
    restricted
        .iter_mut()
        .zip(tangent)
        .for_each(|(restricted_i, tangent_i)| {
            restricted_i
                .iter_mut()
                .zip(tangent_i)
                .for_each(|(restricted_ij, tangent_ij)| {
                    restricted_ij.iter_mut().zip(tangent_ij).for_each(
                        |(restricted_ijk, tangent_ijk)| {
                            restricted_ijk.iter_mut().zip(tangent_ijk).for_each(
                                |(restricted_ijkl, &tangent_ijkl)| *restricted_ijkl = tangent_ijkl,
                            )
                        },
                    )
                })
        });
    restricted
}

/// The force, in the first `D` dimensions of space, that a stress puts on a node, from the
/// gradient vector of its shape function and the weight of the point.
///
/// This holds for whatever has the shape of a stress, as the derivative of a stress with respect
/// to the temperature has.
#[inline]
pub(crate) fn force<const D: usize, U, P, F>(
    stress: &TensorRank2<3, Current, Reference, U>,
    gradient_vector: &GradientVector<D>,
    integration_weight: Quantity<Volume>,
) -> TensorRank1<D, Current, F>
where
    for<'a, 'b> &'a Quantity<U>: Mul<&'b Quantity<ReciprocalLength>, Output = Quantity<P>>,
    Quantity<P>: Sum + Mul<Quantity<Volume>, Output = Quantity<F>>,
{
    let mut force = TensorRank1::zero();
    force
        .iter_mut()
        .zip(stress)
        .for_each(|(force_i, stress_i)| {
            *force_i = stress_i
                .iter()
                .zip(gradient_vector)
                .map(|(stress_ij, gradient_vector_j)| stress_ij * gradient_vector_j)
                .sum::<Quantity<P>>()
                * integration_weight
        });
    force
}

/// The forces, in the first `D` dimensions of space, that a stress puts on the nodes of an
/// element, from the gradient vectors of their shape functions and the weights of the points.
#[inline]
pub(crate) fn forces<'a, F, L, const D: usize>(
    stresses: impl IntoIterator<Item = &'a FirstPiolaKirchhoffStress>,
    gradient_vectors: impl IntoIterator<Item = &'a L>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> F
where
    F: FromIterator<TensorRank1<D, Current, Force>> + Sum,
    L: 'a,
    &'a L: IntoIterator<Item = &'a GradientVector<D>>,
{
    stresses
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(stress, (gradient_vectors, &integration_weight))| {
            gradient_vectors
                .into_iter()
                .map(|gradient_vector| force(stress, gradient_vector, integration_weight))
                .collect::<F>()
        })
        .sum()
}

/// The stiffnesses, in the first `D` dimensions of space, between the nodes of an element, from
/// a tangent, the gradient vectors of the shape functions, and the weights of the points.
#[inline]
pub(crate) fn stiffnesses<'a, M, R, L, const D: usize>(
    tangents: impl IntoIterator<Item = &'a FirstPiolaKirchhoffTangentStiffness>,
    gradient_vectors: impl IntoIterator<Item = &'a L>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> M
where
    M: FromIterator<R> + Sum,
    R: FromIterator<TensorRank2<D, Current, Current, ForcePerLength>>,
    L: 'a,
    &'a L: IntoIterator<Item = &'a GradientVector<D>>,
{
    tangents
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(tangent, (gradient_vectors, integration_weight))| {
            let tangent = restrict::<D, _>(tangent);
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

/// The dampings, in the first `D` dimensions of space, between the nodes of an element, from a
/// tangent, the gradient vectors of the shape functions, and the weights of the points.
#[inline]
pub(crate) fn dampings<'a, M, R, L, const D: usize>(
    tangents: impl IntoIterator<Item = &'a FirstPiolaKirchhoffRateTangentStiffness>,
    gradient_vectors: impl IntoIterator<Item = &'a L>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> M
where
    M: FromIterator<R> + Sum,
    R: FromIterator<TensorRank2<D, Current, Current, ForcePerVelocity>>,
    L: 'a,
    &'a L: IntoIterator<Item = &'a GradientVector<D>>,
{
    tangents
        .into_iter()
        .zip(gradient_vectors.into_iter().zip(integration_weights))
        .map(|(tangent, (gradient_vectors, integration_weight))| {
            let tangent = restrict(tangent);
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
