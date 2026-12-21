#[cfg(test)]
mod test;

use super::{PlanarElementNodalForcesSolid, PlanarElementNodalStiffnessesSolid};
use crate::{
    constitutive::solid::{PlaneStrain, elastic::Elastic},
    domain::item::solid::elastic::ElasticItem,
    fem::element::{
        Element, FiniteElementError,
        planar::{Planar, PlanarElementNodalCoordinates},
        solid::elastic::{nodal_forces_contracted, nodal_stiffnesses_contracted},
    },
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Elastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces_contracted(self, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        nodal_stiffnesses_contracted(self, constitutive_model, nodal_coordinates)
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Elastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        self.element
            .nodal_forces(constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        self.element
            .nodal_stiffnesses(constitutive_model, nodal_coordinates)
    }
}
