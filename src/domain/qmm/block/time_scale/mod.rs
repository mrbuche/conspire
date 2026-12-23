use super::Block;
use crate::{
    constitutive::solid::elastic::Elastic,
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

impl<C> TimeScaleElements<3> for Block<C, Quantity<Density>>
where
    C: Elastic,
{
    fn fastest_time_scale(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Quantity<Time>, ElementModelError> {
        let mut masses = NodalLumpedMasses::zero(nodal_coordinates.len());
        self.nodal_lumped_masses_into(reference_coordinates, &mut masses);
        Ok(time_scale_from_eigenvalue(row_sum_bound(
            self.nodal_stiffnesses(nodal_coordinates)?,
            |node| masses[node],
        )))
    }
}
