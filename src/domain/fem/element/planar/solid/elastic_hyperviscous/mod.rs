#[cfg(test)]
mod test;

use super::super::M;
use crate::{
    constitutive::solid::{PlaneStrain, elastic_hyperviscous::ElasticHyperviscous},
    domain::item::solid::elastic_hyperviscous::ElasticHyperviscousItem,
    fem::element::{
        Element, FiniteElement, FiniteElementError,
        planar::{Planar, PlanarElementNodalCoordinates, PlanarElementNodalVelocities},
        solid::elastic_hyperviscous::{dissipation_potential, viscous_dissipation},
    },
    math::Quantity,
    units::Power,
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticHyperviscousItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: ElasticHyperviscous,
    Self: FiniteElement<G, M, N, N>,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        viscous_dissipation(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn dissipation_potential(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        dissipation_potential(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ElasticHyperviscousItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: ElasticHyperviscous,
    Self: FiniteElement<G, M, N, N>,
    Element<2, G, N, O>: FiniteElement<G, M, N, N>,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        self.element
            .viscous_dissipation(constitutive_model, nodal_coordinates, nodal_velocities)
    }
    fn dissipation_potential(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        self.element
            .dissipation_potential(constitutive_model, nodal_coordinates, nodal_velocities)
    }
}
