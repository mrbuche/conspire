use crate::{
    domain::{
        Blocks, ElementModelError, Model, NodalCoordinates, NodalReferenceCoordinates,
        block::{Elements, lumped::LumpedItems},
        solid::elastic::ElasticItems,
        time_scale::{largest_eigenvalue, time_scale_from_eigenvalue},
    },
    math::Quantity,
    units::{Density, Mass, RateSquared, Time},
};

/// Elements that report how fast their motion can be.
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub trait TimeScaleElements<const D: usize>
where
    Self: Elements,
{
    /// The shortest time scale among the elements at the given coordinates, the
    /// reciprocal of the highest angular frequency, which bounds a stable explicit time step.
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Time>, ElementModelError>;
}

impl<B> TimeScaleElements<3> for B
where
    B: ElasticItems<3> + LumpedItems<Density, Lump = Quantity<Mass>>,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        (0..self.number_of_items())
            .try_fold(Quantity::<RateSquared>::default(), |largest, item| {
                let stiffnesses = self.stiffnesses_of(item, nodal_coordinates)?;
                let masses: Vec<Quantity<Mass>> = self
                    .lumps_of(item, reference_coordinates)
                    .into_iter()
                    .flat_map(|mass| [mass; 3])
                    .collect();
                Ok(largest.max(largest_eigenvalue(
                    masses.len(),
                    |row, column| stiffnesses[row / 3][column / 3][row % 3][column % 3],
                    &masses,
                )))
            })
            .map(time_scale_from_eigenvalue)
    }
}

impl<B, const D: usize> TimeScaleElements<D> for Model<B, D>
where
    B: TimeScaleElements<D>,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        self.blocks
            .fastest_time_scale(reference_coordinates, nodal_coordinates)
    }
}

impl<B1, B2, const D: usize> TimeScaleElements<D> for Blocks<B1, B2>
where
    B1: TimeScaleElements<D>,
    B2: TimeScaleElements<D>,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        Ok(self
            .0
            .fastest_time_scale(reference_coordinates, nodal_coordinates)?
            .min(
                self.1
                    .fastest_time_scale(reference_coordinates, nodal_coordinates)
                    .map_err(|error| error.in_block(self.0.number_of_blocks()))?,
            ))
    }
}
