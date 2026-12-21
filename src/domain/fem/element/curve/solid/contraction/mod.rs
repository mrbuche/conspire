use super::completion_rate;
use crate::{
    domain::item::solid::{
        contraction::{Contracted, ForcesFromStresses, StiffnessesFromTangents},
        projection::forces,
    },
    fem::element::{
        ElementNodalCoordinates, FiniteElementError,
        curve::{CurveElement, CurveFiniteElement},
        solid::{ElementNodalForcesSolid, ElementNodalStiffnessesSolid},
    },
    math::{IDENTITY, Quantity, Tensor, TensorList, TensorRank1, TensorRank2},
    mechanics::{FirstPiolaKirchhoffStressList, FirstPiolaKirchhoffTangentStiffnessList},
    units::StressPerArea,
};

impl<const G: usize, const N: usize, const O: usize> Contracted for CurveElement<3, G, N, O>
where
    Self: CurveFiniteElement<3, G, N, N>,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Stresses = FirstPiolaKirchhoffStressList<G>;
    type Tangents = FirstPiolaKirchhoffTangentStiffnessList<G>;
    type Error = FiniteElementError;
}

impl<const G: usize, const N: usize, const O: usize> ForcesFromStresses for CurveElement<3, G, N, O>
where
    Self: CurveFiniteElement<3, G, N, N>,
{
    #[inline]
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        _: &ElementNodalCoordinates<N>,
    ) -> Self::Forces {
        forces(stresses, &self.gradient_vectors, &self.integration_weights)
    }
}

impl<const G: usize, const N: usize, const O: usize> StiffnessesFromTangents
    for CurveElement<3, G, N, O>
where
    Self: CurveFiniteElement<3, G, N, N>,
{
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Self::Stiffnesses {
        tangents
            .iter()
            .zip(
                self.gradient_vectors().iter().zip(
                    self.integration_weights.iter().zip(
                        self.reference_tangents().iter().zip(
                            Self::tangents(nodal_coordinates)
                                .into_iter()
                                .zip(Self::tangent_gradients(nodal_coordinates)),
                        ),
                    ),
                ),
            )
            .map(
                |(
                    tangent_stiffness,
                    (
                        gradient_vectors,
                        (integration_weight, (reference_tangent, (tangent, tangent_gradients))),
                    ),
                )| {
                    gradient_vectors
                        .iter()
                        .map(|gradient_vector_a| {
                            gradient_vectors
                                .iter()
                                .zip(tangent_gradients.iter())
                                .map(|(gradient_vector_b, tangent_gradient_b)| {
                                    let changes = tangent_gradient_b
                                        .iter()
                                        .map(|tangent_gradient_b_n| {
                                            completion_rate(
                                                reference_tangent,
                                                &tangent,
                                                tangent_gradient_b_n,
                                            )
                                        })
                                        .collect::<TensorList<_, 3>>();
                                    (0..3)
                                        .map(|i| {
                                            (0..3)
                                                .map(|n| {
                                                    (0..3)
                                                        .map(|j| {
                                                            (0..3)
                                                                .map(|k| {
                                                                    (0..3)
                                                                        .map(|l| {
                                                                            tangent_stiffness[i][j][k][l]
                                                                                * gradient_vector_a[j]
                                                                                * (IDENTITY[n][k] * gradient_vector_b[l]
                                                                                    + changes[n][k][l])
                                                                        })
                                                                        .sum::<Quantity<StressPerArea>>()
                                                                })
                                                                .sum::<Quantity<StressPerArea>>()
                                                        })
                                                        .sum::<Quantity<StressPerArea>>()
                                                })
                                                .collect::<TensorRank1<_, _, _>>()
                                        })
                                        .collect::<TensorRank2<_, _, _, _>>()
                                        * integration_weight
                                })
                                .collect()
                        })
                        .collect()
                },
            )
            .sum()
    }
}
