#[cfg(test)]
mod test;

mod contraction;
mod elastic;

use crate::{
    domain::item::solid::SolidItem,
    fem::element::{
        ElementNodalCoordinates, ElementNodalVelocities,
        curve::{CurveElement, CurveFiniteElement},
    },
    math::{Current, Reference, Tensor, TensorRank1, TensorRank2},
    mechanics::{
        DeformationGradient, DeformationGradientList, DeformationGradientRate,
        DeformationGradientRateList, Vector,
    },
    units::{Dimensionless, Unit, UnitDiv, UnitMul},
};

impl<const G: usize, const N: usize, const O: usize> SolidItem for CurveElement<3, G, N, O>
where
    Self: CurveFiniteElement<3, G, N, N>,
{
    type Coordinates = ElementNodalCoordinates<N>;
    type Velocities = ElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        self.gradient_vectors()
            .iter()
            .zip(
                Self::tangents(nodal_coordinates)
                    .into_iter()
                    .zip(self.reference_tangents()),
            )
            .map(|(gradient_vectors, (tangent, reference_tangent))| {
                nodal_coordinates
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_coordinate, gradient_vector)| {
                        DeformationGradient::from((nodal_coordinate, gradient_vector))
                    })
                    .sum::<DeformationGradient>()
                    + completion(reference_tangent, tangent)
            })
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        self.gradient_vectors()
            .iter()
            .zip(
                Self::tangents(nodal_coordinates).into_iter().zip(
                    Self::tangent_rates(nodal_coordinates, nodal_velocities)
                        .iter()
                        .zip(self.reference_tangents()),
                ),
            )
            .map(
                |(gradient_vectors, (tangent, (tangent_rate, reference_tangent)))| {
                    nodal_velocities
                        .iter()
                        .zip(gradient_vectors)
                        .map(|(nodal_velocity, gradient_vector)| {
                            DeformationGradientRate::from((nodal_velocity, gradient_vector))
                        })
                        .sum::<DeformationGradientRate>()
                        + completion_rate(reference_tangent, &tangent, tangent_rate)
                },
            )
            .collect()
    }
}

/// The deformation gradient across a curve, with a stretch of one in every direction across it.
///
/// The gradient of the coordinates along the curve is all that the nodes give, and this adds the
/// rest: the rotation that takes the reference tangent to the current one by the shortest turn,
/// with the part of it along the curve removed, so that the gradient is the stretch along the
/// curve and the rotation across it. It is the curve analogue of the normal that the surface
/// element adds, and the state is one of strain along the curve alone, uniaxial strain.
///
/// The rotation is $`\mathbf{Q} = \mathbf{I} + 2\mathbf{t}\otimes\mathbf{T} -
/// (\mathbf{T} + \mathbf{t})\otimes(\mathbf{T} + \mathbf{t})/(1 + \mathbf{T}\cdot\mathbf{t})`$
/// for the reference tangent $`\mathbf{T}`$ and the current tangent $`\mathbf{t}`$. It fails when
/// the curve has turned a half circle from its reference direction, because the shortest turn is
/// then any half turn about an axis across the curve, and not one.
fn completion(
    reference_tangent: &Vector<Reference>,
    tangent: Vector<Current>,
) -> DeformationGradient {
    let cosine = &tangent * Vector::from(reference_tangent);
    (0..3)
        .map(|k| {
            (0..3)
                .map(|l| {
                    (if k == l { 1.0 } else { 0.0 }) + tangent[k] * reference_tangent[l]
                        - (reference_tangent[k] + tangent[k]) * (reference_tangent[l] + tangent[l])
                            / (1.0 + cosine)
                })
                .collect()
        })
        .collect()
}

/// The derivative of the deformation gradient across a curve in the direction of a change of the
/// tangent, which is its rate for a rate of the tangent.
fn completion_rate<U>(
    reference_tangent: &Vector<Reference>,
    tangent: &Vector<Current>,
    tangent_rate: &TensorRank1<3, Current, U>,
) -> TensorRank2<3, Current, Reference, U>
where
    U: Unit + UnitDiv<Dimensionless, Output = U>,
    Dimensionless: UnitMul<U, Output = U>,
{
    let cosine = tangent * Vector::from(reference_tangent);
    let cosine_rate = tangent_rate * Vector::from(reference_tangent);
    (0..3)
        .map(|k| {
            (0..3)
                .map(|l| {
                    let (sum_k, sum_l) = (
                        reference_tangent[k] + tangent[k],
                        reference_tangent[l] + tangent[l],
                    );
                    tangent_rate[k] * reference_tangent[l]
                        - (tangent_rate[k] * sum_l + sum_k * tangent_rate[l]) / (1.0 + cosine)
                        + sum_k * sum_l * cosine_rate / ((1.0 + cosine) * (1.0 + cosine))
                })
                .collect()
        })
        .collect()
}
