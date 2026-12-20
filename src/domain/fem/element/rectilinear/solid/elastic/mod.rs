#[cfg(test)]
mod test;

use super::{RectilinearElementNodalForcesSolid, RectilinearElementNodalStiffnessesSolid};
use crate::{
    constitutive::solid::elastic::Elastic,
    domain::item::solid::elastic::ElasticItem,
    fem::element::{
        Element, FiniteElementError,
        rectilinear::RectilinearElementNodalCoordinates,
        solid::elastic::{nodal_forces_contracted, nodal_stiffnesses_contracted},
    },
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<C> for Element<1, G, N, O>
where
    C: Elastic,
{
    type Forces = RectilinearElementNodalForcesSolid<N>;
    type Stiffnesses = RectilinearElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &RectilinearElementNodalCoordinates<N>,
    ) -> Result<RectilinearElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces_contracted(self, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &RectilinearElementNodalCoordinates<N>,
    ) -> Result<RectilinearElementNodalStiffnessesSolid<N>, FiniteElementError> {
        nodal_stiffnesses_contracted(self, constitutive_model, nodal_coordinates)
    }
}
