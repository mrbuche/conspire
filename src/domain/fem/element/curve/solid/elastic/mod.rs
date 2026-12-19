#[cfg(test)]
mod test;

use super::completion_rate;
use crate::{
    constitutive::solid::elastic::Elastic,
    domain::{
        error::element::AtPoints,
        item::solid::{SolidItem, elastic::ElasticItem},
    },
    fem::element::{
        ElementNodalCoordinates, FiniteElement, FiniteElementError,
        curve::{CurveElement, CurveFiniteElement},
        solid::{
            ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidFiniteElement,
            elastic::nodal_forces,
        },
    },
    math::{IDENTITY, Quantity, Tensor, TensorList, TensorRank1, TensorRank2},
    mechanics::FirstPiolaKirchhoffTangentStiffnessList,
    units::StressPerArea,
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<C> for CurveElement<3, G, N, O>
where
    C: Elastic,
    Self: SolidFiniteElement<G, 1, N, N> + CurveFiniteElement<3, G, N, N>,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<ElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces(
            self,
            constitutive_model,
            self.gradient_vectors(),
            nodal_coordinates,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<ElementNodalStiffnessesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_tangent_stiffnesses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(deformation_gradient)
            })
            .collect_at_points::<FirstPiolaKirchhoffTangentStiffnessList<G>>()?;
        Ok(first_piola_kirchhoff_tangent_stiffnesses
            .iter()
            .zip(
                self.gradient_vectors().iter().zip(
                    self.integration_weights().iter().zip(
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
            .sum())
    }
}
