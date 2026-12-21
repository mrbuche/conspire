use super::super::Node;
use crate::{
    constitutive::ConstitutiveError,
    domain::item::solid::{
        SolidItem,
        contraction::{
            Contracted, ContractedWithRates, DampingsFromRateTangents, ForcesFromStresses,
            StiffnessesFromTangents,
        },
        projection::{force, restrict},
    },
    math::{ContractSecondFourthWithFirst, Current, TensorRank1, TensorRank2},
    mechanics::{
        DeformationGradient, DeformationGradientRate, FirstPiolaKirchhoffRateTangentStiffnessList,
        FirstPiolaKirchhoffStressList, FirstPiolaKirchhoffTangentStiffnessList,
    },
    units::{Force, ForcePerLength, ForcePerVelocity},
};

type NodalForces<const D: usize> = Vec<TensorRank1<D, Current, Force>>;
type NodalStiffnesses<const D: usize> = Vec<Vec<TensorRank2<D, Current, Current, ForcePerLength>>>;
type NodalDampings<const D: usize> = Vec<Vec<TensorRank2<D, Current, Current, ForcePerVelocity>>>;

impl<const D: usize> Contracted for Node<D>
where
    Self: SolidItem<DeformationGradients = DeformationGradient>,
{
    type Forces = NodalForces<D>;
    type Stiffnesses = NodalStiffnesses<D>;
    type Stresses = FirstPiolaKirchhoffStressList<1>;
    type Tangents = FirstPiolaKirchhoffTangentStiffnessList<1>;
    type Error = ConstitutiveError;
}

impl<const D: usize> ForcesFromStresses for Node<D>
where
    Self: SolidItem<DeformationGradients = DeformationGradient>,
{
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<1>,
        _: &Self::Coordinates,
    ) -> NodalForces<D> {
        self.gradient_vectors()
            .iter()
            .map(|gradient_vector| force(&stresses[0], gradient_vector, self.volume))
            .collect()
    }
}

impl<const D: usize> StiffnessesFromTangents for Node<D>
where
    Self: SolidItem<DeformationGradients = DeformationGradient>,
{
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<1>,
        _: &Self::Coordinates,
    ) -> NodalStiffnesses<D> {
        let tangent = restrict::<D, _>(&tangents[0]);
        self.gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        tangent
                            .contract_second_fourth_with_first(gradient_vector_a, gradient_vector_b)
                            * self.volume
                    })
                    .collect()
            })
            .collect()
    }
}

impl<const D: usize> ContractedWithRates for Node<D>
where
    Self: SolidItem<
            DeformationGradients = DeformationGradient,
            DeformationGradientRates = DeformationGradientRate,
        >,
{
    type RateTangents = FirstPiolaKirchhoffRateTangentStiffnessList<1>;
}

impl<const D: usize> DampingsFromRateTangents for Node<D>
where
    Self: SolidItem<
            DeformationGradients = DeformationGradient,
            DeformationGradientRates = DeformationGradientRate,
        >,
{
    type Dampings = NodalDampings<D>;
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<1>,
        _: &Self::Coordinates,
    ) -> NodalDampings<D> {
        let rate_tangent = restrict::<D, _>(&rate_tangents[0]);
        self.gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        rate_tangent
                            .contract_second_fourth_with_first(gradient_vector_a, gradient_vector_b)
                            * self.volume
                    })
                    .collect()
            })
            .collect()
    }
}
