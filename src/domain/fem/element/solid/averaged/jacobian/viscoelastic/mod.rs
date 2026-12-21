#[cfg(test)]
mod test;

use super::{AveragedJacobianElement, Averaging};
use crate::{
    constitutive::{ConstitutiveError, Unavailable, solid::viscoelastic::Viscoelastic},
    domain::item::solid::{SolidItem, viscoelastic::ViscoelasticItem},
    fem::element::{
        FiniteElement, FiniteElementError, IntegrationData,
        solid::viscoelastic::nodal_forces_contracted,
    },
    math::{Current, TensorRank1List, TensorRank2List2D},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Force, ForcePerLength, ForcePerVelocity, Length, Velocity},
};

impl<E, A, C, const G: usize, const M: usize, const N: usize> ViscoelasticItem<C>
    for AveragedJacobianElement<E, A>
where
    C: Viscoelastic,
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
    type Dampings = TensorRank2List2D<M, Current, Current, N, N, ForcePerVelocity>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
        nodal_velocities: &TensorRank1List<M, Current, N, Velocity>,
    ) -> Result<TensorRank1List<M, Current, N, Force>, FiniteElementError> {
        nodal_forces_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_stiffnesses(
        &self,
        _: &C,
        _: &TensorRank1List<M, Current, N, Length>,
        _: &TensorRank1List<M, Current, N, Velocity>,
    ) -> Result<TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>, FiniteElementError>
    {
        Err(
            ConstitutiveError::Unavailable(Unavailable::ViscousStiffnessesOfAveragedJacobian)
                .into(),
        )
    }
    fn nodal_dampings(
        &self,
        _: &C,
        _: &TensorRank1List<M, Current, N, Length>,
        _: &TensorRank1List<M, Current, N, Velocity>,
    ) -> Result<TensorRank2List2D<M, Current, Current, N, N, ForcePerVelocity>, FiniteElementError>
    {
        Err(
            ConstitutiveError::Unavailable(Unavailable::ViscousStiffnessesOfAveragedJacobian)
                .into(),
        )
    }
}
