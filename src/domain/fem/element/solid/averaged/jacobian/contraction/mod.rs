use super::{AveragedJacobianElement, Averaging, Coefficients, rescaled};
use crate::{
    domain::item::solid::{
        SolidItem,
        contraction::{
            Contracted, ContractedWithRates, DampingsFromRateTangents, ForcesFromStresses,
            StiffnessesFromStressesAndTangents, StiffnessesFromStressesTangentsAndRateTangents,
        },
        projection::restrict,
    },
    fem::element::{FiniteElement, FiniteElementError, IntegrationData},
    math::{
        ContractFirstSecondWithFirstSecond, ContractSecondFourthWithFirst,
        ContractThirdFourthWithFirstSecond, Current, Projection, Quantity, Rank2, Tensor,
        TensorRank1, TensorRank1List, TensorRank1List2D, TensorRank2, TensorRank2List2D,
    },
    mechanics::{
        DeformationGradientList, DeformationGradientRateList,
        FirstPiolaKirchhoffRateTangentStiffnessList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
    units::{Force, ForcePerLength, ForcePerVelocity, Length, Rate, ReciprocalLength, Velocity},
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

    fn shares_and_mean_volume_changes(
        &self,
        volume_changes: &TensorRank1List2D<M, Current, N, G, ReciprocalLength>,
        coefficients: &Coefficients<G>,
        jacobians: &TensorRank1<G, Projection>,
        averaged_jacobian: Quantity,
    ) -> (
        TensorRank1<G, Projection>,
        TensorRank1List<M, Current, N, ReciprocalLength>,
    ) {
        let shares = coefficients
            .iter()
            .zip(jacobians)
            .map(|(coefficient, jacobian)| coefficient * jacobian / averaged_jacobian)
            .collect();
        let mean_volume_changes = volume_changes
            .iter()
            .zip(&shares)
            .map(|(volume_change, &share)| volume_change * share)
            .sum();
        (shares, mean_volume_changes)
    }
}

impl<E, A, const G: usize, const M: usize, const N: usize> Contracted
    for AveragedJacobianElement<E, A>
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
    type Forces = TensorRank1List<M, Current, N, Force>;
    type Stiffnesses = TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>;
    type Stresses = FirstPiolaKirchhoffStressList<G>;
    type Tangents = FirstPiolaKirchhoffTangentStiffnessList<G>;
    type Error = FiniteElementError;
}

impl<E, A, const G: usize, const M: usize, const N: usize> ForcesFromStresses
    for AveragedJacobianElement<E, A>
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
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> TensorRank1List<M, Current, N, Force> {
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
            .zip(stresses)
            .enumerate()
            .map(
                |(point, (((deformation_gradient, &jacobian), volume_changes), stress))| {
                    let weight = self.element.integration_weight_at(point);
                    let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                    let averaged_deformation_gradient = rescaled::<M>(deformation_gradient, scale);
                    let first_piola_kirchhoff_stress = stress.restrict::<M>();
                    let mean_pressure = (&first_piola_kirchhoff_stress
                        * averaged_deformation_gradient.restrict::<M>().transpose())
                    .trace()
                        / M as f64;
                    self.element
                        .gradient_vectors_at(point)
                        .iter()
                        .zip(&mean_volume_changes)
                        .zip(volume_changes)
                        .map(|((gradient_vector, mean_volume_change), volume_change)| {
                            (&first_piola_kirchhoff_stress * gradient_vector) * (weight * scale)
                                + ((mean_volume_change - volume_change) * weight) * mean_pressure
                        })
                        .collect()
                },
            )
            .sum()
    }
}

impl<E, A, const G: usize, const M: usize, const N: usize> StiffnessesFromStressesAndTangents
    for AveragedJacobianElement<E, A>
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
    fn contract_stiffnesses_with_stresses(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> TensorRank2List2D<M, Current, Current, N, N, ForcePerLength> {
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        let (coefficients, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        let volume_changes = self.volume_changes(&deformation_gradients);
        let (shares, mean_volume_changes) = self.shares_and_mean_volume_changes(
            &volume_changes,
            &coefficients,
            &jacobians,
            averaged_jacobian,
        );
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
            .zip(stresses)
            .zip(tangents)
            .enumerate()
            .map(
                |(
                    point,
                    ((((deformation_gradient, &jacobian), volume_changes), stress), tangent),
                )| {
                    let weight = self.element.integration_weight_at(point);
                    let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                    let averaged_deformation_gradient = rescaled::<M>(deformation_gradient, scale);
                    let first_piola_kirchhoff_stress = stress.restrict::<M>();
                    let tangent = restrict::<M, _>(tangent);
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
                    let on_stress = (&tangent)
                        .contract_first_second_with_first_second(&averaged_deformation_gradient)
                        + &first_piola_kirchhoff_stress;
                    let on_both = (&on_stress * averaged_deformation_gradient.transpose()).trace();
                    let gradient_vectors = self.element.gradient_vectors_at(point);
                    (0..N)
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
                        .collect()
                },
            )
            .sum()
    }
}

impl<E, A, const G: usize, const M: usize, const N: usize> ContractedWithRates
    for AveragedJacobianElement<E, A>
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
    type RateTangents = FirstPiolaKirchhoffRateTangentStiffnessList<G>;
}

impl<E, A, const G: usize, const M: usize, const N: usize> DampingsFromRateTangents
    for AveragedJacobianElement<E, A>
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
    type Dampings = TensorRank2List2D<M, Current, Current, N, N, ForcePerVelocity>;
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> TensorRank2List2D<M, Current, Current, N, N, ForcePerVelocity> {
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        let (coefficients, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        let volume_changes = self.volume_changes(&deformation_gradients);
        let (_, mean_volume_changes) = self.shares_and_mean_volume_changes(
            &volume_changes,
            &coefficients,
            &jacobians,
            averaged_jacobian,
        );
        deformation_gradients
            .iter()
            .zip(&jacobians)
            .zip(&volume_changes)
            .zip(rate_tangents)
            .enumerate()
            .map(
                |(point, (((deformation_gradient, &jacobian), volume_changes), rate_tangent))| {
                    let weight = self.element.integration_weight_at(point);
                    let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                    let averaged_deformation_gradient =
                        rescaled::<M>(deformation_gradient, scale).restrict::<M>();
                    let rate_tangent = restrict::<M, _>(rate_tangent);
                    let on_gradient = rate_tangent
                        .clone()
                        .contract_third_fourth_with_first_second(&averaged_deformation_gradient);
                    let on_stress = (&rate_tangent)
                        .contract_first_second_with_first_second(&averaged_deformation_gradient);
                    let on_both = (&on_stress * averaged_deformation_gradient.transpose()).trace();
                    let gradient_vectors = self.element.gradient_vectors_at(point);
                    (0..N)
                        .map(|node_a| {
                            let relative_a = &mean_volume_changes[node_a] - &volume_changes[node_a];
                            let stress_a = &on_gradient * &gradient_vectors[node_a];
                            (0..N)
                                .map(|node_b| {
                                    let relative_b =
                                        &mean_volume_changes[node_b] - &volume_changes[node_b];
                                    let stress_b = &on_stress * &gradient_vectors[node_b];
                                    (rate_tangent.contract_second_fourth_with_first(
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
                                })
                                .collect()
                        })
                        .collect()
                },
            )
            .sum()
    }
}

impl<E, A, const G: usize, const M: usize, const N: usize>
    StiffnessesFromStressesTangentsAndRateTangents for AveragedJacobianElement<E, A>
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
    fn contract_stiffnesses_with_rates(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
        nodal_velocities: &TensorRank1List<M, Current, N, Velocity>,
    ) -> TensorRank2List2D<M, Current, Current, N, N, ForcePerLength> {
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        let rates = self
            .element
            .deformation_gradient_rates(nodal_coordinates, nodal_velocities);
        let (coefficients, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        let volume_changes = self.volume_changes(&deformation_gradients);
        let (shares, mean_volume_changes) = self.shares_and_mean_volume_changes(
            &volume_changes,
            &coefficients,
            &jacobians,
            averaged_jacobian,
        );
        let velocity_gradients = deformation_gradients
            .iter()
            .zip(&rates)
            .map(|(deformation_gradient, rate)| {
                rate.restrict::<M>() * deformation_gradient.restrict::<M>().inverse()
            })
            .collect::<Vec<_>>();
        let logarithmic_rates = velocity_gradients
            .iter()
            .map(|velocity_gradient| velocity_gradient.trace())
            .collect::<Vec<_>>();
        let averaged_logarithmic_rate = shares
            .iter()
            .zip(&logarithmic_rates)
            .map(|(&share, &logarithmic_rate)| logarithmic_rate * share)
            .sum::<Quantity<Rate>>();
        let shared_changes = (0..N)
            .map(|node| {
                shares
                    .iter()
                    .zip(&velocity_gradients)
                    .zip(&logarithmic_rates)
                    .zip(&volume_changes)
                    .map(
                        |(((&share, velocity_gradient), &logarithmic_rate), volume_changes)| {
                            (&volume_changes[node] * logarithmic_rate
                                - velocity_gradient.transpose() * &volume_changes[node])
                                * share
                        },
                    )
                    .sum::<TensorRank1<M, Current, _>>()
            })
            .collect::<Vec<_>>();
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
            .zip(stresses)
            .zip(tangents)
            .zip(rate_tangents)
            .zip(rates.iter().zip(&velocity_gradients))
            .zip(&logarithmic_rates)
            .enumerate()
            .map(
                |(
                    point,
                    (
                        (
                            (
                                (
                                    (((deformation_gradient, &jacobian), volume_changes), stress),
                                    tangent,
                                ),
                                rate_tangent,
                            ),
                            (rate, velocity_gradient),
                        ),
                        &logarithmic_rate,
                    ),
                )| {
                    let weight = self.element.integration_weight_at(point);
                    let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                    let relative_rate = averaged_logarithmic_rate - logarithmic_rate;
                    let first_piola_kirchhoff_stress = stress.restrict::<M>();
                    let tangent = restrict::<M, _>(tangent);
                    let rate_tangent = restrict::<M, _>(rate_tangent);
                    let averaged_deformation_gradient =
                        rescaled::<M>(deformation_gradient, scale).restrict::<M>();
                    let rate = rate.restrict::<M>();
                    let mean_pressure = (&first_piola_kirchhoff_stress
                        * averaged_deformation_gradient.transpose())
                    .trace()
                        / M as f64;
                    let tangent_on_gradient = tangent
                        .clone()
                        .contract_third_fourth_with_first_second(&averaged_deformation_gradient);
                    let rate_tangent_on_gradient = rate_tangent
                        .clone()
                        .contract_third_fourth_with_first_second(&averaged_deformation_gradient);
                    let rate_tangent_on_rate = rate_tangent
                        .clone()
                        .contract_third_fourth_with_first_second(&rate);
                    let gradient_on_tangent = (&tangent)
                        .contract_first_second_with_first_second(&averaged_deformation_gradient);
                    let gradient_on_rate_tangent = (&rate_tangent)
                        .contract_first_second_with_first_second(&averaged_deformation_gradient);
                    let ratio = relative_rate / M as f64;
                    let on_tangent_both =
                        (&gradient_on_tangent * averaged_deformation_gradient.transpose()).trace();
                    let on_tangent = gradient_on_tangent
                        + &gradient_on_rate_tangent * ratio
                        + &first_piola_kirchhoff_stress;
                    let on_stress_rate = (&gradient_on_rate_tangent * rate.transpose()).trace();
                    let on_rate_tangent = (&gradient_on_rate_tangent
                        * averaged_deformation_gradient.transpose())
                    .trace();
                    let radial =
                        (on_tangent_both + on_stress_rate * scale + on_rate_tangent * ratio)
                            / M as f64
                            + mean_pressure;
                    let tangential = on_rate_tangent / M as f64;
                    let on_gradient = &first_piola_kirchhoff_stress
                        + tangent_on_gradient
                        + rate_tangent_on_rate * scale
                        + &rate_tangent_on_gradient * ratio;
                    let gradient_vectors = self.element.gradient_vectors_at(point);
                    let relative_changes = (0..N)
                        .map(|node| &mean_volume_changes[node] - &volume_changes[node])
                        .collect::<Vec<_>>();
                    let rate_changes = (0..N)
                        .map(|node| {
                            &shared_changes[node]
                                - &mean_volume_changes[node] * averaged_logarithmic_rate
                                + velocity_gradient.transpose() * &volume_changes[node]
                        })
                        .collect::<Vec<_>>();
                    (0..N)
                        .map(|node_a| {
                            let relative_a = &relative_changes[node_a];
                            let stress_a = &on_gradient * &gradient_vectors[node_a];
                            let rate_a = &rate_tangent_on_gradient * &gradient_vectors[node_a];
                            (0..N)
                                .map(|node_b| {
                                    let relative_b = &relative_changes[node_b];
                                    let rate_b = &rate_changes[node_b];
                                    let stress_b = &on_tangent * &gradient_vectors[node_b];
                                    let exchange = volume_exchanges[node_a][node_b].clone()
                                        - TensorRank2::from((
                                            &mean_volume_changes[node_a],
                                            &mean_volume_changes[node_b],
                                        ))
                                        + TensorRank2::from((
                                            &volume_changes[node_b],
                                            &volume_changes[node_a],
                                        ));
                                    ((tangent.contract_second_fourth_with_first(
                                        &gradient_vectors[node_a],
                                        &gradient_vectors[node_b],
                                    ) + rate_tangent.contract_second_fourth_with_first(
                                        &gradient_vectors[node_a],
                                        &gradient_vectors[node_b],
                                    ) * ratio)
                                        * (scale * scale)
                                        + (TensorRank2::from((&stress_a, relative_b))
                                            + TensorRank2::from((&stress_b, relative_a))
                                                .transpose()
                                            + TensorRank2::from((&rate_a, rate_b)))
                                            * (scale / M as f64)
                                        + (TensorRank2::from((
                                            &(relative_b * (radial / M as f64)),
                                            relative_a,
                                        )) + TensorRank2::from((
                                            &(rate_b * (tangential / M as f64)),
                                            relative_a,
                                        )))
                                        .transpose())
                                        * weight
                                        + exchange * (mean_pressure * weight)
                                })
                                .collect()
                        })
                        .collect()
                },
            )
            .sum()
    }
}
