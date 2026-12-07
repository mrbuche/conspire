#[cfg(test)]
mod test;

use crate::{
    math::{Current, Quantity, Reference, Tensor, TensorArray, TensorRank1, TensorRank2},
    mechanics::{
        DeformationGradient, DeformationGradientRate, FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness,
    },
    units::{Dimensionless, Force, ForcePerLength, Rate, ReciprocalLength, Volume},
};

pub(crate) fn deformation_gradient(
    in_plane: &TensorRank2<2, Current, Reference, Dimensionless>,
) -> DeformationGradient {
    let mut deformation_gradient = DeformationGradient::identity();
    deformation_gradient
        .iter_mut()
        .zip(in_plane.iter())
        .for_each(|(row, in_plane_row)| {
            row.iter_mut()
                .zip(in_plane_row.iter())
                .for_each(|(entry, &in_plane_entry)| *entry = in_plane_entry)
        });
    deformation_gradient
}

pub(crate) fn deformation_gradient_rate(
    in_plane: &TensorRank2<2, Current, Reference, Rate>,
) -> DeformationGradientRate {
    let mut rate = DeformationGradientRate::zero();
    rate.iter_mut()
        .zip(in_plane.iter())
        .for_each(|(row, in_plane_row)| {
            row.iter_mut()
                .zip(in_plane_row.iter())
                .for_each(|(entry, &in_plane_entry)| *entry = in_plane_entry)
        });
    rate
}

pub(crate) fn force(
    stress: &FirstPiolaKirchhoffStress,
    gradient_vector: &TensorRank1<2, Reference, ReciprocalLength>,
    volume: Quantity<Volume>,
) -> TensorRank1<2, Current, Force> {
    let mut force = TensorRank1::zero();
    force
        .iter_mut()
        .zip(stress.iter())
        .for_each(|(force_i, stress_i)| {
            *force_i = stress_i
                .iter()
                .zip(gradient_vector.iter())
                .map(|(stress_ij, gradient_vector_j)| stress_ij * gradient_vector_j)
                .sum::<Quantity<_>>()
                * volume
        });
    force
}

pub(crate) fn stiffness(
    tangent: &FirstPiolaKirchhoffTangentStiffness,
    gradient_vector_a: &TensorRank1<2, Reference, ReciprocalLength>,
    gradient_vector_b: &TensorRank1<2, Reference, ReciprocalLength>,
    volume: Quantity<Volume>,
) -> TensorRank2<2, Current, Current, ForcePerLength> {
    let mut stiffness = TensorRank2::zero();
    stiffness
        .iter_mut()
        .zip(tangent.iter())
        .for_each(|(stiffness_i, tangent_i)| {
            tangent_i.iter().zip(gradient_vector_a.iter()).for_each(
                |(tangent_ij, gradient_vector_a_j)| {
                    stiffness_i.iter_mut().zip(tangent_ij.iter()).for_each(
                        |(stiffness_ik, tangent_ijk)| {
                            *stiffness_ik += tangent_ijk
                                .iter()
                                .zip(gradient_vector_b.iter())
                                .map(|(tangent_ijkl, gradient_vector_b_l)| {
                                    tangent_ijkl * gradient_vector_a_j * gradient_vector_b_l
                                })
                                .sum::<Quantity<_>>()
                                * volume
                        },
                    )
                },
            )
        });
    stiffness
}
