#[cfg(test)]
mod test;

use super::{AveragedJacobianElement, Averaging, rescaled};
use crate::{
    constitutive::{ConstitutiveError, Unavailable, solid::elastic::Elastic},
    domain::item::solid::{SolidItem, elastic::ElasticItem},
    fem::element::{FiniteElement, FiniteElementError, IntegrationData},
    math::{Current, Rank2, Tensor, TensorRank1List, TensorRank1List2D, TensorRank2List2D},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Force, ForcePerLength, Length, ReciprocalLength, Velocity},
};

impl<E, A, const G: usize, const M: usize, const N: usize> AveragedJacobianElement<E, A>
where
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
    /// The change of the logarithm of the Jacobian at each point with the coordinates of a node.
    ///
    /// This is the inverse transpose of the deformation gradient times the gradient vector.
    fn volume_changes(
        &self,
        deformation_gradients: &DeformationGradientList<G>,
    ) -> TensorRank1List2D<M, Current, N, G, ReciprocalLength> {
        deformation_gradients
            .iter()
            .enumerate()
            .map(|(point, deformation_gradient)| {
                let inverse_transpose = deformation_gradient.restrict::<M>().inverse_transpose();
                self.element
                    .gradient_vectors_at(point)
                    .iter()
                    .map(|gradient_vector| &inverse_transpose * gradient_vector)
                    .collect()
            })
            .collect()
    }
}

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
    /// The nodal forces, which are the derivative of the energy of the deformation gradients
    /// that share the averaged Jacobian.
    ///
    /// At a point, the stress at the averaged deformation gradient gives the force
    /// `s P G` of the scaled gradient, and the change of the scale gives the force
    /// `(P:F̄/M) (∇ln J̄ - ∇ln J)` of the averaged volume change, where `P:F̄/M` is the mean
    /// pressure.
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> Result<TensorRank1List<M, Current, N, Force>, FiniteElementError> {
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        let (coefficients, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        let volume_changes = self.volume_changes(&deformation_gradients);
        let mean_volume_changes = volume_changes
            .iter()
            .zip(&coefficients)
            .zip(&jacobians)
            .map(|((volume_change, coefficient), jacobian)| {
                volume_change * (coefficient * jacobian / averaged_jacobian)
            })
            .sum::<TensorRank1List<_, _, _, _>>();
        deformation_gradients
            .iter()
            .zip(&jacobians)
            .zip(&volume_changes)
            .enumerate()
            .map(
                |(point, ((deformation_gradient, &jacobian), volume_changes))| {
                    let weight = self.element.integration_weight_at(point);
                    let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                    let averaged_deformation_gradient = rescaled::<M>(deformation_gradient, scale);
                    let first_piola_kirchhoff_stress = constitutive_model
                        .first_piola_kirchhoff_stress(&averaged_deformation_gradient)
                        .map_err(|error| FiniteElementError::new(Some(point), error))?
                        .restrict::<M>();
                    let mean_pressure = (&first_piola_kirchhoff_stress
                        * averaged_deformation_gradient.restrict::<M>().transpose())
                    .trace()
                        / M as f64;
                    Ok(self
                        .element
                        .gradient_vectors_at(point)
                        .iter()
                        .zip(&mean_volume_changes)
                        .zip(volume_changes)
                        .map(|((gradient_vector, mean_volume_change), volume_change)| {
                            (&first_piola_kirchhoff_stress * gradient_vector) * (weight * scale)
                                + ((mean_volume_change - volume_change) * weight) * mean_pressure
                        })
                        .collect())
                },
            )
            .sum()
    }
    /// The stiffnesses, which are not available until the tangent that couples the points is
    /// derived.
    fn nodal_stiffnesses(
        &self,
        _: &C,
        _: &TensorRank1List<M, Current, N, Length>,
    ) -> Result<TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>, FiniteElementError>
    {
        Err(ConstitutiveError::Unavailable(Unavailable::StiffnessesOfAveragedJacobian).into())
    }
}
