#[cfg(test)]
mod test;

use super::{AveragedJacobianElement, Averaging};
use crate::{
    constitutive::solid::elastic::Elastic,
    domain::item::solid::{
        SolidItem,
        elastic::{
            ElasticItem, nodal_forces_contracted, nodal_stiffnesses_with_stresses_contracted,
        },
    },
    fem::element::{FiniteElement, FiniteElementError, IntegrationData},
    math::{Current, TensorRank1List, TensorRank2List2D},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Force, ForcePerLength, Length, Velocity},
};

impl<E, A, C, const G: usize, const M: usize, const N: usize> ElasticItem<C>
    for AveragedJacobianElement<E, A>
where
    C: Elastic,
    E: FiniteElement<G, M, N, N>
        + IntegrationData<G, N, M>
        + SolidItem<
            Coordinates = TensorRank1List<M, Current, N, Length>,
            Velocities = TensorRank1List<M, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
    A: Averaging,
{
    type Forces = TensorRank1List<M, Current, N, Force>;
    type Stiffnesses = TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> Result<TensorRank1List<M, Current, N, Force>, FiniteElementError> {
        nodal_forces_contracted(self, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> Result<TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>, FiniteElementError>
    {
        nodal_stiffnesses_with_stresses_contracted(self, constitutive_model, nodal_coordinates)
    }
}
