use crate::domain::thermal::NodalTemperatures;
#[cfg(test)]
pub mod test;

use crate::{
    constitutive::multiphysics::ThermoelasticThermalConduction,
    domain::{
        item::lumped::LumpedItem,
        time_scale::{
            diffusive_time_scale_from_eigenvalue, largest_eigenvalue, time_scale_from_eigenvalue,
        },
    },
    fem::{
        ElementModelError, NodalCoordinates, NodalReferenceCoordinates,
        block::{Block, Densities, HeatCapacities, thermal::ThermalElements},
        element::{
            ElementNodalReferenceCoordinates, FiniteElementError,
            multiphysics::solid_thermal::thermoelastic_thermal_conduction::steady::ThermoelasticThermalConductionFiniteElement,
            solid::mass::{ElementNodalLumpedMasses, IntegrationDensities},
            thermal::capacity::{ElementNodalLumpedHeatCapacities, IntegrationHeatCapacities},
        },
        multiphysics::solid_thermal::thermoelastic_thermal_conduction::dynamics::time_scale::ThermoelasticThermalConductionTimeScaleElements,
    },
    math::Quantity,
    units::{Density, Time, VolumetricHeatCapacity},
};
use core::any::type_name;

impl<C, F, R, H, const G: usize, const M: usize, const N: usize, const P: usize>
    ThermoelasticThermalConductionTimeScaleElements<M> for Block<C, F, G, M, N, P, R, H>
where
    C: ThermoelasticThermalConduction<M>,
    F: ThermoelasticThermalConductionFiniteElement<C, G, M, N, P>
        + LumpedItem<
            Density,
            Coordinates = ElementNodalReferenceCoordinates<N, M>,
            Properties = IntegrationDensities<G>,
            Lumped = ElementNodalLumpedMasses<P>,
        > + LumpedItem<
            VolumetricHeatCapacity,
            Coordinates = ElementNodalReferenceCoordinates<N, M>,
            Properties = IntegrationHeatCapacities<G>,
            Lumped = ElementNodalLumpedHeatCapacities<P>,
        >,
    R: Densities<G>,
    H: HeatCapacities<G>,
{
    fn fastest_time_scales(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<M>,
        nodal_coordinates: &NodalCoordinates<M>,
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
                    let masses = LumpedItem::<Density>::nodal_lumped(
                        element,
                        &self.density().at(element_index),
                        &reference,
                    );
                    let capacities = LumpedItem::<VolumetricHeatCapacity>::nodal_lumped(
                        element,
                        &self.heat_capacity().at(element_index),
                        &reference,
                    );
                    let masses = (0..P)
                        .flat_map(|node| [masses[node]; M])
                        .collect::<Vec<_>>();
                    let wave_eigenvalue = largest_eigenvalue(
                        masses.len(),
                        |row, column| solid[row / M][column / M][row % M][column % M],
                        &masses,
                    );
                    let eigenvalue = largest_eigenvalue(
                        N,
                        |row, column| thermal[row][column],
                        capacities.as_slice(),
                    );
                    Ok::<_, FiniteElementError>((
                        wave.min(time_scale_from_eigenvalue(wave_eigenvalue)),
                        diffusion.min(diffusive_time_scale_from_eigenvalue(eigenvalue)),
                    ))
                },
            )
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
}
