#[cfg(test)]
mod test;

use super::{AveragedJacobianElement, Averaging, rescaled};
use crate::{
    constitutive::solid::elastic::Elastic,
    domain::item::solid::{SolidItem, elastic::ElasticItem, projection::restrict},
    fem::element::{FiniteElement, FiniteElementError, IntegrationData},
    math::{
        ContractSecondFourthWithFirst, ContractThirdFourthWithFirstSecond, Current, Projection,
        Rank2, Tensor, TensorRank1, TensorRank1List, TensorRank1List2D, TensorRank2,
        TensorRank2List2D,
    },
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
    /// The nodal stiffnesses, which are the derivative of the nodal forces.
    ///
    /// At a point, with the scale `s`, the stress `P` and the tangent `A` at the averaged
    /// deformation gradient `F̄`, the mean pressure `m = P:F̄/M`, and the change `r` of the
    /// averaged volume change relative to that of the point, the stiffness between two nodes is
    ///
    /// `w [ s² A(G_a, G_b) + (s/M) (P + A:F̄) G_a ⊗ r_b + (s/M) r_a ⊗ (F̄:A + P) G_b`
    /// `+ ((F̄:A + P):F̄/M²) r_a ⊗ r_b + m ∂r_a/∂x_b ]`,
    ///
    /// where `∂r_a/∂x_b` is the exchange of volume between the nodes, which couples every point
    /// to every other through the Jacobian that they share.
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> Result<TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>, FiniteElementError>
    {
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        let (coefficients, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        let volume_changes = self.volume_changes(&deformation_gradients);
        let shares = coefficients
            .iter()
            .zip(&jacobians)
            .map(|(coefficient, jacobian)| coefficient * jacobian / averaged_jacobian)
            .collect::<TensorRank1<G, Projection>>();
        let mean_volume_changes = volume_changes
            .iter()
            .zip(&shares)
            .map(|(volume_change, &share)| volume_change * share)
            .sum::<TensorRank1List<_, _, _, _>>();
        let volume_exchanges = (0..N)
            .map(|node_a| {
                (0..N)
                    .map(|node_b| {
                        volume_changes
                            .iter()
                            .zip(&shares)
                            .map(|(volume_change, share)| {
                                (TensorRank2::from((
                                    &volume_change[node_a],
                                    &volume_change[node_b],
                                )) - TensorRank2::from((
                                    &volume_change[node_b],
                                    &volume_change[node_a],
                                ))) * share
                            })
                            .sum()
                    })
                    .collect()
            })
            .collect::<TensorRank2List2D<_, _, _, N, N, _>>();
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
                    let tangent = restrict::<M, _>(
                        &constitutive_model
                            .first_piola_kirchhoff_tangent_stiffness(&averaged_deformation_gradient)
                            .map_err(|error| FiniteElementError::new(Some(point), error))?,
                    );
                    let averaged_deformation_gradient =
                        averaged_deformation_gradient.restrict::<M>();
                    let mean_pressure = (&first_piola_kirchhoff_stress
                        * averaged_deformation_gradient.transpose())
                    .trace()
                        / M as f64;
                    let on_gradient = tangent
                        .clone()
                        .contract_third_fourth_with_first_second(&averaged_deformation_gradient)
                        + &first_piola_kirchhoff_stress;
                    let on_stress = tangent
                        .iter()
                        .zip(&averaged_deformation_gradient)
                        .flat_map(|(tangent_i, deformation_gradient_i)| {
                            tangent_i.iter().zip(deformation_gradient_i).map(
                                |(tangent_ij, deformation_gradient_ij)| {
                                    tangent_ij * deformation_gradient_ij
                                },
                            )
                        })
                        .sum::<TensorRank2<_, _, _, _>>()
                        + &first_piola_kirchhoff_stress;
                    let on_both = (&on_stress * averaged_deformation_gradient.transpose()).trace();
                    let gradient_vectors = self.element.gradient_vectors_at(point);
                    Ok((0..N)
                        .map(|node_a| {
                            let relative_a = &mean_volume_changes[node_a] - &volume_changes[node_a];
                            let stress_a = &on_gradient * &gradient_vectors[node_a];
                            (0..N)
                                .map(|node_b| {
                                    let relative_b =
                                        &mean_volume_changes[node_b] - &volume_changes[node_b];
                                    let stress_b = &on_stress * &gradient_vectors[node_b];
                                    let exchange = volume_exchanges[node_a][node_b].clone()
                                        - TensorRank2::from((
                                            &mean_volume_changes[node_a],
                                            &mean_volume_changes[node_b],
                                        ))
                                        + TensorRank2::from((
                                            &volume_changes[node_b],
                                            &volume_changes[node_a],
                                        ));
                                    (tangent.contract_second_fourth_with_first(
                                        &gradient_vectors[node_a],
                                        &gradient_vectors[node_b],
                                    ) * (scale * scale)
                                        + (TensorRank2::from((&stress_a, &relative_b))
                                            + TensorRank2::from((&stress_b, &relative_a))
                                                .transpose())
                                            * (scale / M as f64)
                                        + TensorRank2::from((
                                            &(&relative_b * (on_both / (M * M) as f64)),
                                            &relative_a,
                                        ))
                                        .transpose())
                                        * weight
                                        + exchange * (mean_pressure * weight)
                                })
                                .collect()
                        })
                        .collect())
                },
            )
            .sum()
    }
}
