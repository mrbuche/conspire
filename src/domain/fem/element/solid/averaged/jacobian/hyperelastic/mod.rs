#[cfg(test)]
mod test;

use super::{AveragedJacobianElement, Averaging};
use crate::{
    constitutive::solid::hyperelastic::Hyperelastic,
    domain::{
        error::element::AtPoints,
        item::solid::{SolidItem, hyperelastic::HyperelasticItem},
    },
    fem::element::{FiniteElement, FiniteElementError, IntegrationData},
    math::{Current, Quantity, Tensor, TensorRank1List},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Energy, Length, Velocity},
};

impl<E, A, C, const G: usize, const M: usize, const N: usize> HyperelasticItem<C>
    for AveragedJacobianElement<E, A>
where
    C: Hyperelastic,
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
    /// The energy of the model at the deformation gradients that share the averaged Jacobian.
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        self.deformation_gradients(nodal_coordinates)
            .iter()
            .zip(self.element.integration_weights())
            .map(|(deformation_gradient, &integration_weight)| {
                constitutive_model
                    .helmholtz_free_energy_density(deformation_gradient)
                    .map(|energy| energy * integration_weight)
            })
            .sum_at_points()
            .map_err(Into::into)
    }
}
