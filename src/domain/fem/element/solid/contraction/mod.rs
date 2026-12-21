use crate::{
    domain::item::solid::{
        SolidItem,
        contraction::{
            Contracted, ContractedWithRates, DampingsFromRateTangents, ForcesFromStresses,
            StiffnessesFromTangents,
        },
        projection::{dampings, forces, stiffnesses},
    },
    fem::element::{Element, FiniteElementError},
    math::{Current, TensorRank1List, TensorRank2List2D},
    mechanics::{
        DeformationGradientList, DeformationGradientRateList,
        FirstPiolaKirchhoffRateTangentStiffnessList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
    units::{Force, ForcePerLength, ForcePerVelocity},
};

impl<const D: usize, const G: usize, const N: usize, const O: usize> Contracted
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    type Forces = TensorRank1List<D, Current, N, Force>;
    type Stiffnesses = TensorRank2List2D<D, Current, Current, N, N, ForcePerLength>;
    type Stresses = FirstPiolaKirchhoffStressList<G>;
    type Tangents = FirstPiolaKirchhoffTangentStiffnessList<G>;
    type Error = FiniteElementError;
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> ForcesFromStresses
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    #[inline]
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        _: &Self::Coordinates,
    ) -> Self::Forces {
        forces(stresses, &self.gradient_vectors, &self.integration_weights)
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> StiffnessesFromTangents
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    #[inline]
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        _: &Self::Coordinates,
    ) -> Self::Stiffnesses {
        stiffnesses(tangents, &self.gradient_vectors, &self.integration_weights)
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> ContractedWithRates
    for Element<D, G, N, O>
where
    Self: SolidItem<
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
    type RateTangents = FirstPiolaKirchhoffRateTangentStiffnessList<G>;
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> DampingsFromRateTangents
    for Element<D, G, N, O>
where
    Self: SolidItem<
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
    type Dampings = TensorRank2List2D<D, Current, Current, N, N, ForcePerVelocity>;
    #[inline]
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        _: &Self::Coordinates,
    ) -> Self::Dampings {
        dampings(
            rate_tangents,
            &self.gradient_vectors,
            &self.integration_weights,
        )
    }
}
