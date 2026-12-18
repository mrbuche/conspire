#[cfg(test)]
mod test;

use crate::{
    math::{Current, Reference, Tensor, TensorArray, TensorRank2},
    mechanics::{DeformationGradient, DeformationGradientRate},
    units::{Dimensionless, Rate},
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
