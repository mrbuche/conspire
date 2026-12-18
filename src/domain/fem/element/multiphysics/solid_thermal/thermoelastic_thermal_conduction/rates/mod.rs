use crate::domain::item::solid::SolidItem;
#[cfg(all(test, feature = "fem"))]
pub mod test;

use super::steady::temperature;
use crate::domain::error::element::AtPoints;
use crate::domain::item::{
    diffusion::projection::force as thermal_force,
    solid::projection::{force as solid_force, restrict},
};
use crate::{
    constitutive::{
        multiphysics::ThermoelasticThermalConduction, solid::thermoelastic::Thermoelastic,
        thermal::conduction::ThermalConduction,
    },
    fem::element::{
        Element, FiniteElement, FiniteElementError,
        multiphysics::solid_thermal::{
            ElementNodalForcesSolidThermal, ElementNodalHeatingStiffnessesSolidThermal,
            ElementNodalHeatingsSolidThermal, ElementNodalStiffnessesSolidThermal,
            SolidThermalFiniteElement,
            thermoelastic_thermal_conduction::steady::ThermoelasticThermalConductionFiniteElement,
        },
        thermal::{ElementNodalTemperatures, ThermalFiniteElement},
    },
    math::{
        ContractSecondFourthWithFirst, ContractWith, Current, Rank2, Tensor, TensorRank1,
        TensorRank1List, TensorTuple,
    },
    units::{Length, Velocity},
};

pub trait ThermoelasticThermalConductionRateFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    C: ThermoelasticThermalConduction<M>,
    Self: SolidThermalFiniteElement<G, M, N, P>,
{
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
        nodal_velocities: &TensorRank1List<M, Current, N, Velocity>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalForcesSolidThermal<N, M>, FiniteElementError>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
        nodal_velocities: &TensorRank1List<M, Current, N, Velocity>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<
        (
            ElementNodalStiffnessesSolidThermal<N, M>,
            ElementNodalHeatingStiffnessesSolidThermal<N, M>,
            ElementNodalHeatingsSolidThermal<N, M>,
        ),
        FiniteElementError,
    >;
}

impl<C, const D: usize, const G: usize, const N: usize, const O: usize>
    ThermoelasticThermalConductionRateFiniteElement<C, G, D, N, N> for Element<D, G, N, O>
where
    C: ThermoelasticThermalConduction<D>,
    Self: SolidThermalFiniteElement<G, D, N, N>,
{
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<D, Current, N, Length>,
        nodal_velocities: &TensorRank1List<D, Current, N, Velocity>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalForcesSolidThermal<N, D>, FiniteElementError> {
        let deformation_gradients = self.deformation_gradients(nodal_coordinates);
        let deformation_gradient_rates =
            self.deformation_gradient_rates(nodal_coordinates, nodal_velocities);
        let temperature_gradients = self.temperature_gradients(nodal_temperatures);
        Self::shape_functions_at_integration_points()
            .iter()
            .zip(
                deformation_gradients.iter().zip(
                    deformation_gradient_rates
                        .iter()
                        .zip(&temperature_gradients),
                ),
            )
            .zip(
                self.gradient_vectors()
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(
                |(
                    (
                        shape_functions,
                        (deformation_gradient, (deformation_gradient_rate, temperature_gradient)),
                    ),
                    (gradient_vectors, &integration_weight),
                )| {
                    let temperature = temperature(shape_functions, nodal_temperatures);
                    let solid_model = constitutive_model.solid_constitutive_model();
                    let first_piola_kirchhoff_stress = solid_model
                        .first_piola_kirchhoff_stress(deformation_gradient, temperature)?;
                    let thermoelastic_heating = solid_model
                        .first_piola_kirchhoff_thermal_tangent(deformation_gradient, temperature)?
                        .contract_with(deformation_gradient_rate)
                        * integration_weight
                        * temperature;
                    let heat_flux = constitutive_model
                        .thermal_constitutive_model()
                        .heat_flux(temperature_gradient)?;
                    Ok(gradient_vectors
                        .iter()
                        .zip(shape_functions)
                        .map(|(gradient_vector, shape_function)| {
                            TensorTuple(
                                solid_force(
                                    &first_piola_kirchhoff_stress,
                                    gradient_vector,
                                    integration_weight,
                                ),
                                thermal_force(&heat_flux, gradient_vector, integration_weight)
                                    - thermoelastic_heating * shape_function,
                            )
                        })
                        .collect())
                },
            )
            .sum_at_points()
            .map_err(Into::into)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<D, Current, N, Length>,
        nodal_velocities: &TensorRank1List<D, Current, N, Velocity>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<
        (
            ElementNodalStiffnessesSolidThermal<N, D>,
            ElementNodalHeatingStiffnessesSolidThermal<N, D>,
            ElementNodalHeatingsSolidThermal<N, D>,
        ),
        FiniteElementError,
    > {
        let (solid, coupling, mut thermal) =
            ThermoelasticThermalConductionFiniteElement::nodal_stiffnesses(
                self,
                constitutive_model,
                nodal_coordinates,
                nodal_temperatures,
            )?;
        let deformation_gradients = self.deformation_gradients(nodal_coordinates);
        let deformation_gradient_rates =
            self.deformation_gradient_rates(nodal_coordinates, nodal_velocities);
        let TensorTuple(heating_stiffnesses, heatings) =
            Self::shape_functions_at_integration_points()
                .iter()
                .zip(
                    deformation_gradients
                        .iter()
                        .zip(&deformation_gradient_rates),
                )
                .zip(
                    self.gradient_vectors()
                        .iter()
                        .zip(self.integration_weights()),
                )
                .map(
                    |(
                        (shape_functions, (deformation_gradient, deformation_gradient_rate)),
                        (gradient_vectors, &integration_weight),
                    )| {
                        let temperature = temperature(shape_functions, nodal_temperatures);
                        let solid_model = constitutive_model.solid_constitutive_model();
                        let thermal_tangent = solid_model.first_piola_kirchhoff_thermal_tangent(
                            deformation_gradient,
                            temperature,
                        )?;
                        let thermal_tangent_stiffness = solid_model
                            .first_piola_kirchhoff_thermal_tangent_stiffness(
                                deformation_gradient,
                                temperature,
                            )?;
                        let mixed_tangent_stiffness =
                            restrict(&solid_model.first_piola_kirchhoff_mixed_tangent_stiffness(
                                deformation_gradient,
                                temperature,
                            )?) * temperature
                                * integration_weight;
                        let heating_rate = (thermal_tangent
                            .contract_with(deformation_gradient_rate)
                            + thermal_tangent_stiffness.contract_with(deformation_gradient_rate)
                                * temperature)
                            * integration_weight;
                        shape_functions.iter().zip(thermal.iter_mut()).for_each(
                            |(shape_function_a, thermal_a)| {
                                thermal_a.iter_mut().zip(shape_functions).for_each(
                                    |(thermal_ab, shape_function_b)| {
                                        *thermal_ab -=
                                            heating_rate * shape_function_a * shape_function_b
                                    },
                                )
                            },
                        );
                        let stiffness_column = |gradient_vector_b| {
                            gradient_vectors
                                .iter()
                                .zip(nodal_velocities)
                                .map(|(gradient_vector_c, velocity_c)| {
                                    mixed_tangent_stiffness
                                        .contract_second_fourth_with_first(
                                            gradient_vector_c,
                                            gradient_vector_b,
                                        )
                                        .transpose()
                                        * velocity_c
                                })
                                .sum::<TensorRank1<_, _, _>>()
                        };
                        Ok(TensorTuple(
                            shape_functions
                                .iter()
                                .map(|shape_function_a| {
                                    gradient_vectors
                                        .iter()
                                        .map(|gradient_vector_b| {
                                            -stiffness_column(gradient_vector_b) * shape_function_a
                                        })
                                        .collect()
                                })
                                .collect(),
                            shape_functions
                                .iter()
                                .map(|shape_function_a| {
                                    gradient_vectors
                                        .iter()
                                        .map(|gradient_vector_b| {
                                            -(solid_force(
                                                &thermal_tangent,
                                                gradient_vector_b,
                                                integration_weight,
                                            ) * temperature)
                                                * shape_function_a
                                        })
                                        .collect()
                                })
                                .collect(),
                        ))
                    },
                )
                .sum_at_points()?;
        Ok(((solid, coupling, thermal), heating_stiffnesses, heatings))
    }
}
