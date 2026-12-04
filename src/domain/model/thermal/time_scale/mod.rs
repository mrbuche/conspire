use crate::{
    constitutive::{diffusion::Diffusive, thermal::conduction::ThermalConduction},
    domain::{
        Blocks, ElementModelError, Locate, Model, NodalReferenceCoordinates,
        block::{Elements, diffusion::DiffusionItems, lumped::LumpedItems},
        element::diffusion::DiffusionElement,
        thermal::NodalTemperatures,
        time_scale::{diffusive_time_scale_from_eigenvalue, largest_eigenvalue},
    },
    math::Quantity,
    units::{HeatCapacity, Power, Rate, Time, VolumetricHeatCapacity},
};
use core::ops::Index;

/// Elements that report how fast their diffusion can be.
pub trait ThermalTimeScaleElements<const D: usize>
where
    Self: Elements,
{
    /// The shortest time scale among the elements at the given temperatures, the reciprocal of
    /// the largest eigenvalue of the lumped heat capacity inverted against the conduction
    /// tangent, which bounds a stable explicit time step.
    fn fastest_diffusive_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Time>, ElementModelError>;
}

impl<B> ThermalTimeScaleElements<3> for B
where
    B: DiffusionItems + LumpedItems<VolumetricHeatCapacity, Lump = Quantity<HeatCapacity>>,
    B::Model: ThermalConduction,
    <<B as DiffusionItems>::Item as DiffusionElement<B::Model>>::Stiffnesses:
        Index<usize, Output: Index<usize, Output = Quantity<<Power as Diffusive>::Stiffness>>>,
    <<B as DiffusionItems>::Item as DiffusionElement<B::Model>>::Error: Locate,
{
    fn fastest_diffusive_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Time>, ElementModelError> {
        (0..self.number_of_items())
            .try_fold(Quantity::<Rate>::default(), |largest, item| {
                let stiffnesses = self.stiffnesses_of(item, nodal_temperatures)?;
                let capacities = self.lumps_of(item, reference_coordinates);
                Ok(largest.max(largest_eigenvalue(
                    capacities.len(),
                    |row, column| stiffnesses[row][column],
                    &capacities,
                )))
            })
            .map(diffusive_time_scale_from_eigenvalue)
    }
}

impl<B, const D: usize> ThermalTimeScaleElements<D> for Model<B, D>
where
    B: ThermalTimeScaleElements<D>,
{
    fn fastest_diffusive_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Time>, ElementModelError> {
        self.blocks
            .fastest_diffusive_time_scale(reference_coordinates, nodal_temperatures)
    }
}

impl<B1, B2, const D: usize> ThermalTimeScaleElements<D> for Blocks<B1, B2>
where
    B1: ThermalTimeScaleElements<D>,
    B2: ThermalTimeScaleElements<D>,
{
    fn fastest_diffusive_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Time>, ElementModelError> {
        Ok(self
            .0
            .fastest_diffusive_time_scale(reference_coordinates, nodal_temperatures)?
            .min(
                self.1
                    .fastest_diffusive_time_scale(reference_coordinates, nodal_temperatures)
                    .map_err(|error| error.in_block(self.0.number_of_blocks()))?,
            ))
    }
}
