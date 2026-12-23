use super::Block;
use crate::{
    domain::{
        ElementModelError, NodalCoordinates, NodalReferenceCoordinates,
        nodal::block::solid::rate::row_sum_bound,
        solid::{
            elastic::ElasticElements,
            mass::{LumpedMassElements, NodalLumpedMasses},
            time_scale::TimeScaleElements,
        },
        time_scale::time_scale_from_eigenvalue,
    },
    math::{Quantity, Tensor},
    units::{Density, Time},
};

impl<C, const D: usize> TimeScaleElements<D> for Block<C, Quantity<Density>, D>
where
    Self: LumpedMassElements<D> + ElasticElements<D>,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        let mut masses = NodalLumpedMasses::zero(nodal_coordinates.len());
        self.nodal_lumped_masses_into(reference_coordinates, &mut masses);
        Ok(time_scale_from_eigenvalue(row_sum_bound(
            self.nodal_stiffnesses(nodal_coordinates)?,
            |node| masses[node],
        )))
    }
}
