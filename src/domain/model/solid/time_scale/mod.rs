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

/// What a block says about how fast the motion of its items can be.
///
/// The rate squared is the largest eigenvalue of the lumped masses inverted against the
/// stiffness, or a bound of it. By default it is the largest of what each item has of it, which
/// is the rate squared of the item alone. A block whose items are not stiff across the nodes that
/// they lump to, as a node is across its neighbors, says what it bounds it by instead.
pub trait ElasticRateItems<const D: usize>
where
    Self: ElasticItems<D> + LumpedItems<Density, D, Lump = Quantity<Mass>>,
{
    /// The largest rate squared, or a bound of it, at the given coordinates.
    fn largest_squared_rate(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<RateSquared>, ElementModelError> {
        (0..self.number_of_items()).try_fold(Quantity::default(), |largest, item| {
            let stiffnesses = self.stiffnesses_of(item, nodal_coordinates)?;
            let masses: Vec<Quantity<Mass>> = self
                .lumps_of(item, reference_coordinates)
                .into_iter()
                .flat_map(|mass| [mass; D])
                .collect();
            Ok(largest.max(largest_eigenvalue(
                masses.len(),
                |row, column| stiffnesses[row / D][column / D][row % D][column % D],
                &masses,
            )))
        })
    }
}

impl<B, const D: usize> TimeScaleElements<D> for B
where
    B: ElasticRateItems<D>,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        self.largest_squared_rate(reference_coordinates, nodal_coordinates)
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
