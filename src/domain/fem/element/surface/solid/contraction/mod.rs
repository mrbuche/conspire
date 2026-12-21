use crate::{
    domain::item::solid::{
        contraction::{
            Contracted, ContractedWithRates, DampingsFromRateTangents, ForcesFromStresses,
            StiffnessesFromTangents,
        },
        projection::forces,
    },
    fem::element::{
        ElementNodalCoordinates, FiniteElementError,
        solid::{ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid},
        surface::{SurfaceElement, SurfaceFiniteElement},
    },
    math::{
        Current, IDENTITY, Quantity, Reference, Tensor, TensorRank2, TensorRank2List2D,
        TensorRank4List,
    },
    mechanics::{
        FirstPiolaKirchhoffRateTangentStiffnessList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
    units::{ReciprocalLength, UnitMul, Volume},
};

impl<const G: usize, const N: usize, const O: usize> Contracted for SurfaceElement<G, N, O>
where
    Self: SurfaceFiniteElement<G, N, N>,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Stresses = FirstPiolaKirchhoffStressList<G>;
    type Tangents = FirstPiolaKirchhoffTangentStiffnessList<G>;
    type Error = FiniteElementError;
}

impl<const G: usize, const N: usize, const O: usize> ForcesFromStresses for SurfaceElement<G, N, O>
where
    Self: SurfaceFiniteElement<G, N, N>,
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
    for SurfaceElement<G, N, O>
where
    Self: SurfaceFiniteElement<G, N, N>,
{
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Self::Stiffnesses {
        contract_tangents(self, tangents, nodal_coordinates)
    }
}

impl<const G: usize, const N: usize, const O: usize> ContractedWithRates for SurfaceElement<G, N, O>
where
    Self: SurfaceFiniteElement<G, N, N>,
{
    type RateTangents = FirstPiolaKirchhoffRateTangentStiffnessList<G>;
}

impl<const G: usize, const N: usize, const O: usize> DampingsFromRateTangents
    for SurfaceElement<G, N, O>
where
    Self: SurfaceFiniteElement<G, N, N>,
{
    type Dampings = ElementNodalDampingsSolid<N>;
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Self::Dampings {
        contract_tangents(self, rate_tangents, nodal_coordinates)
    }
}

fn contract_tangents<const G: usize, const N: usize, const O: usize, U, A, P, W>(
    element: &SurfaceElement<G, N, O>,
    tangents: &TensorRank4List<3, Current, Reference, Current, Reference, G, U>,
    nodal_coordinates: &ElementNodalCoordinates<N>,
) -> TensorRank2List2D<3, Current, Current, N, N, W>
where
    SurfaceElement<G, N, O>: SurfaceFiniteElement<G, N, N>,
    U: UnitMul<ReciprocalLength, Output = A>,
    A: UnitMul<ReciprocalLength, Output = P>,
    P: UnitMul<Volume, Output = W>,
{
    tangents
        .iter()
        .zip(
            element.gradient_vectors()
                .iter()
                .zip(element.integration_weights.iter()
                .zip(element.reference_normals().iter()
                .zip(SurfaceElement::<G, N, O>::normal_gradients(nodal_coordinates))
            )
            ),
        )
        .map(
            |(
                tangent,
                (gradient_vectors, (integration_weight, (reference_normal, normal_gradients))),
            )| {
                gradient_vectors.iter()
                .map(|gradient_vector_a|
                    gradient_vectors.iter()
                    .zip(normal_gradients.iter())
                    .map(|(gradient_vector_b, normal_gradient_b)|
                        tangent.iter()
                        .map(|tangent_m|
                            IDENTITY.iter()
                            .zip(normal_gradient_b.iter())
                            .map(|(identity_n, normal_gradient_b_n)|
                                tangent_m.iter()
                                .zip(gradient_vector_a.iter())
                                .map(|(tangent_mj, gradient_vector_a_j)|
                                    tangent_mj.iter()
                                    .zip(identity_n.iter()
                                    .zip(normal_gradient_b_n.iter()))
                                    .map(|(tangent_mjk, (identity_nk, normal_gradient_b_n_k))|
                                        tangent_mjk.iter()
                                        .zip(gradient_vector_b.iter()
                                        .zip(reference_normal.iter()))
                                        .map(|(tangent_mjkl, (gradient_vector_b_l, reference_normal_l))|
                                            tangent_mjkl * gradient_vector_a_j * (
                                                identity_nk * gradient_vector_b_l + normal_gradient_b_n_k * reference_normal_l
                                            )
                                        ).sum::<Quantity<P>>()
                                    ).sum::<Quantity<P>>()
                                ).sum::<Quantity<P>>()
                            ).collect()
                        ).collect::<TensorRank2<_, _, _, _>>() * integration_weight
                    ).collect()
                ).collect()
            }
        )
        .sum()
}
