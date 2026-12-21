#[cfg(test)]
mod test;

use super::{
    PlanarElementNodalDampingsSolid, PlanarElementNodalForcesSolid,
    PlanarElementNodalStiffnessesSolid,
};
use crate::{
    constitutive::solid::{PlaneStrain, viscoelastic::Viscoelastic},
    domain::item::solid::viscoelastic::ViscoelasticItem,
    fem::element::{
        Element, FiniteElementError,
        planar::{Planar, PlanarElementNodalCoordinates, PlanarElementNodalVelocities},
        solid::viscoelastic::{
            nodal_dampings_contracted, nodal_forces_contracted, nodal_stiffnesses_contracted,
        },
    },
};

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Viscoelastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Dampings = PlanarElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        nodal_stiffnesses_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalDampingsSolid<N>, FiniteElementError> {
        nodal_dampings_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Viscoelastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Dampings = PlanarElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        self.element
            .nodal_forces(constitutive_model, nodal_coordinates, nodal_velocities)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        self.element
            .nodal_stiffnesses(constitutive_model, nodal_coordinates, nodal_velocities)
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalDampingsSolid<N>, FiniteElementError> {
        self.element
            .nodal_dampings(constitutive_model, nodal_coordinates, nodal_velocities)
    }
}
