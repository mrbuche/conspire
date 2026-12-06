use crate::{
    constitutive::{diffusion::Diffusive, thermal::conduction::ThermalConduction},
    domain::{
        Blocks, ElementModelError, Locate, Model, NodalReferenceCoordinates,
        block::{Elements, diffusion::DiffusionItems, lumped::LumpedItems},
        item::diffusion::DiffusionItem,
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

/// What a block says about how fast the heat of its items can diffuse.
///
/// The rate is the largest eigenvalue of the lumped heat capacity inverted against the
/// conduction tangent, or a bound of it. By default it is the largest of what each item has of
/// it, which is the rate of the item alone. A block whose items are not stiff across the nodes
/// that they lump to, as a node is across its neighbors, says what it bounds it by instead.
pub trait ThermalRateItems<const D: usize>
where
    Self: DiffusionItems<D> + LumpedItems<VolumetricHeatCapacity, D, Lump = Quantity<HeatCapacity>>,
{
    /// The largest rate, or a bound of it, at the given temperatures.
    fn largest_diffusive_rate(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Rate>, ElementModelError>
    where
        Self::Model: ThermalConduction<D>,
        <<Self as DiffusionItems<D>>::Item as DiffusionItem<Self::Model, D>>::Stiffnesses:
            Index<usize, Output: Index<usize, Output = Quantity<<Power as Diffusive>::Stiffness>>>,
        <<Self as DiffusionItems<D>>::Item as DiffusionItem<Self::Model, D>>::Error: Locate,
    {
        (0..self.number_of_items()).try_fold(Quantity::default(), |largest, item| {
            let stiffnesses = self.stiffnesses_of(item, nodal_temperatures)?;
            let capacities = self.lumps_of(item, reference_coordinates);
            Ok(largest.max(largest_eigenvalue(
                capacities.len(),
                |row, column| stiffnesses[row][column],
                &capacities,
            )))
        })
    }
}

impl<B, const D: usize> ThermalTimeScaleElements<D> for B
where
    B: ThermalRateItems<D>,
    B::Model: ThermalConduction<D>,
    <<B as DiffusionItems<D>>::Item as DiffusionItem<B::Model, D>>::Stiffnesses:
        Index<usize, Output: Index<usize, Output = Quantity<<Power as Diffusive>::Stiffness>>>,
    <<B as DiffusionItems<D>>::Item as DiffusionItem<B::Model, D>>::Error: Locate,
{
    fn fastest_diffusive_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Time>, ElementModelError> {
        self.largest_diffusive_rate(reference_coordinates, nodal_temperatures)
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
