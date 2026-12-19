#[cfg(test)]
mod test;

use crate::{
    math::{Current, Reference, Tensor, TensorArray, TensorRank2},
    mechanics::{DeformationGradient, DeformationGradientRate},
    units::{Dimensionless, Rate},
};

/// The deformation gradient in three dimensions of a deformation gradient in the first `D`
/// dimensions of space, which is all of it for three.
///
/// A model is in three dimensions, whatever the dimension of the element it is used in, so an
/// element of fewer dimensions is in plane strain, or in uniaxial strain for one: it does not
/// stretch or shear out of the dimensions that it has.
pub(crate) fn deformation_gradient<const D: usize>(
    embedded: &TensorRank2<D, Current, Reference, Dimensionless>,
) -> DeformationGradient {
    let mut deformation_gradient = DeformationGradient::identity();
    deformation_gradient
        .iter_mut()
        .zip(embedded)
        .for_each(|(row, embedded_row)| {
            row.iter_mut()
                .zip(embedded_row)
                .for_each(|(entry, &embedded_entry)| *entry = embedded_entry)
        });
    deformation_gradient
}

/// The rate of the deformation gradient in three dimensions of one in the first `D` dimensions of
/// space, which is all of it for three.
pub(crate) fn deformation_gradient_rate<const D: usize>(
    embedded: &TensorRank2<D, Current, Reference, Rate>,
) -> DeformationGradientRate {
    let mut rate = DeformationGradientRate::zero();
    rate.iter_mut()
        .zip(embedded)
        .for_each(|(row, embedded_row)| {
            row.iter_mut()
                .zip(embedded_row)
                .for_each(|(entry, &embedded_entry)| *entry = embedded_entry)
        });
    rate
}
