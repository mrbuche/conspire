#[cfg(test)]
pub mod test;

use crate::{
    constitutive::multiphysics::ThermoelasticThermalConduction,
    domain::{
        element::lumped::LumpedElement,
        time_scale::{diffusive_time_scale_from_eigenvalue, largest_eigenvalue},
    },
    fem::{
        ElementModelError, NodalCoordinates, NodalReferenceCoordinates,
        block::{
            Block, Densities, HeatCapacities,
            thermal::{NodalTemperatures, ThermalElements},
        },
        element::{
            ElementNodalReferenceCoordinates, FiniteElementError,
            multiphysics::solid_thermal::thermoelastic_thermal_conduction::steady::ThermoelasticThermalConductionFiniteElement,
            solid::mass::{ElementNodalLumpedMasses, IntegrationDensities},
            thermal::capacity::{ElementNodalLumpedHeatCapacities, IntegrationHeatCapacities},
            time_scale::fastest_time_scale,
        },
        multiphysics::solid_thermal::thermoelastic_thermal_conduction::dynamics::time_scale::ThermoelasticThermalConductionTimeScaleElements,
    },
    math::Quantity,
    units::{Density, Time, VolumetricHeatCapacity},
};
use core::any::type_name;

impl<C, F, R, H, const G: usize, const M: usize, const N: usize, const P: usize>
    ThermoelasticThermalConductionTimeScaleElements for Block<C, F, G, M, N, P, R, H>
where
    C: ThermoelasticThermalConduction,
    F: ThermoelasticThermalConductionFiniteElement<C, G, M, N, P>
        + LumpedElement<
            Density,
            Coordinates = ElementNodalReferenceCoordinates<N>,
            Properties = IntegrationDensities<G>,
            Lumped = ElementNodalLumpedMasses<P>,
        > + LumpedElement<
            VolumetricHeatCapacity,
            Coordinates = ElementNodalReferenceCoordinates<N>,
            Properties = IntegrationHeatCapacities<G>,
            Lumped = ElementNodalLumpedHeatCapacities<P>,
        >,
    R: Densities<G>,
    H: HeatCapacities<G>,
{
    fn fastest_time_scales(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<(Quantity<Time>, Quantity<Time>), ElementModelError> {
        self.elements()
            .iter()
            .zip(self.connectivity())
            .enumerate()
            .try_fold(
                (Time::seconds(f64::INFINITY), Time::seconds(f64::INFINITY)),
                |(wave, diffusion), (element_index, (element, nodes))| {
                    let (solid, _, thermal) = element.nodal_stiffnesses(
                        self.constitutive_model(),
                        &Self::element_coordinates(nodal_coordinates, nodes),
                        &self.nodal_temperatures_element(nodes, nodal_temperatures),
                    )?;
                    let reference = Self::element_coordinates(reference_coordinates, nodes);
                    let masses = LumpedElement::<Density>::nodal_lumped(
                        element,
                        &self.density().at(element_index),
                        &reference,
                    );
                    let capacities = LumpedElement::<VolumetricHeatCapacity>::nodal_lumped(
                        element,
                        &self.heat_capacity().at(element_index),
                        &reference,
                    );
                    let eigenvalue = largest_eigenvalue(
                        N,
                        |row, column| thermal[row][column],
                        capacities.as_slice(),
                    );
                    Ok::<_, FiniteElementError>((
                        wave.min(fastest_time_scale(&solid, &masses)),
                        diffusion.min(diffusive_time_scale_from_eigenvalue(eigenvalue)),
                    ))
                },
            )
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
}
