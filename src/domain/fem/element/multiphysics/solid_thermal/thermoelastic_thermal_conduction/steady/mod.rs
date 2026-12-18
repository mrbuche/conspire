use crate::domain::item::solid::SolidItem;
#[cfg(all(test, feature = "fem"))]
pub mod test;

use crate::domain::error::element::AtPoints;
use crate::domain::item::{
    diffusion::projection::{force as thermal_force, stiffnesses as thermal_stiffnesses},
    solid::projection::{force as solid_force, stiffnesses as solid_stiffnesses},
};
use crate::{
    constitutive::{
        multiphysics::ThermoelasticThermalConduction, solid::thermoelastic::Thermoelastic,
        thermal::conduction::ThermalConduction,
    },
    fem::element::{
        Element, FiniteElement, FiniteElementError, ShapeFunctions,
        multiphysics::solid_thermal::{
            ElementNodalForcesSolidThermal, ElementNodalStiffnessesSolidThermal,
            SolidThermalFiniteElement,
        },
        thermal::{ElementNodalTemperatures, ThermalFiniteElement},
    },
    math::{Current, Quantity, Tensor, TensorRank1List, TensorTuple},
    units::{Length, Power, Temperature},
};

pub trait ThermoelasticThermalConductionFiniteElement<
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
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalForcesSolidThermal<N, M>, FiniteElementError>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalStiffnessesSolidThermal<N, M>, FiniteElementError>;
}

pub(super) fn temperature<const N: usize>(
    shape_functions: &ShapeFunctions<N>,
    nodal_temperatures: &ElementNodalTemperatures<N>,
) -> Quantity<Temperature> {
    nodal_temperatures
        .iter()
        .zip(shape_functions.iter())
        .map(|(nodal_temperature, shape_function)| nodal_temperature * shape_function)
        .sum()
}

impl<C, const D: usize, const G: usize, const N: usize, const O: usize>
    ThermoelasticThermalConductionFiniteElement<C, G, D, N, N> for Element<D, G, N, O>
where
    C: ThermoelasticThermalConduction<D>,
    Self: SolidThermalFiniteElement<G, D, N, N>,
{
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<D, Current, N, Length>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalForcesSolidThermal<N, D>, FiniteElementError> {
        let deformation_gradients = self.deformation_gradients(nodal_coordinates);
        let temperature_gradients = self.temperature_gradients(nodal_temperatures);
        Self::shape_functions_at_integration_points()
            .iter()
            .zip(deformation_gradients.iter().zip(&temperature_gradients))
            .zip(
                self.gradient_vectors()
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(
                |(
                    (shape_functions, (deformation_gradient, temperature_gradient)),
                    (gradient_vectors, &integration_weight),
                )| {
                    let first_piola_kirchhoff_stress = constitutive_model
                        .solid_constitutive_model()
                        .first_piola_kirchhoff_stress(
                            deformation_gradient,
                            temperature(shape_functions, nodal_temperatures),
                        )?;
                    let heat_flux = constitutive_model
                        .thermal_constitutive_model()
                        .heat_flux(temperature_gradient)?;
                    Ok(gradient_vectors
                        .iter()
                        .map(|gradient_vector| {
                            TensorTuple(
                                solid_force(
                                    &first_piola_kirchhoff_stress,
                                    gradient_vector,
                                    integration_weight,
                                ),
                                thermal_force(&heat_flux, gradient_vector, integration_weight),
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
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalStiffnessesSolidThermal<N, D>, FiniteElementError> {
        let deformation_gradients = self.deformation_gradients(nodal_coordinates);
        let temperature_gradients = self.temperature_gradients(nodal_temperatures);
        let TensorTuple(TensorTuple(solid, coupling), thermal) =
            Self::shape_functions_at_integration_points()
                .iter()
                .zip(deformation_gradients.iter().zip(&temperature_gradients))
                .zip(
                    self.gradient_vectors()
                        .iter()
                        .zip(self.integration_weights()),
                )
                .map(
                    |(
                        (shape_functions, (deformation_gradient, temperature_gradient)),
                        (gradient_vectors, &integration_weight),
                    )| {
                        let temperature = temperature(shape_functions, nodal_temperatures);
                        let solid_model = constitutive_model.solid_constitutive_model();
                        let first_piola_kirchhoff_tangent_stiffness = solid_model
                            .first_piola_kirchhoff_tangent_stiffness(
                                deformation_gradient,
                                temperature,
                            )?;
                        let first_piola_kirchhoff_thermal_tangent = solid_model
                            .first_piola_kirchhoff_thermal_tangent(
                                deformation_gradient,
                                temperature,
                            )?;
                        let heat_flux_tangent = constitutive_model
                            .thermal_constitutive_model()
                            .heat_flux_tangent(temperature_gradient)?;
                        Ok(TensorTuple(
                            TensorTuple(
                                solid_stiffnesses(
                                    [&first_piola_kirchhoff_tangent_stiffness],
                                    [gradient_vectors],
                                    [&integration_weight],
                                ),
                                gradient_vectors
                                    .iter()
                                    .map(|gradient_vector_a| {
                                        shape_functions
                                            .iter()
                                            .map(|shape_function_b| {
                                                solid_force(
                                                    &first_piola_kirchhoff_thermal_tangent,
                                                    gradient_vector_a,
                                                    integration_weight,
                                                ) * shape_function_b
                                            })
                                            .collect()
                                    })
                                    .collect(),
                            ),
                            thermal_stiffnesses::<_, _, Power, _, _>(
                                [&heat_flux_tangent],
                                [gradient_vectors],
                                [&integration_weight],
                            ),
                        ))
                    },
                )
                .sum_at_points()?;
        Ok((solid, coupling, thermal))
    }
}
