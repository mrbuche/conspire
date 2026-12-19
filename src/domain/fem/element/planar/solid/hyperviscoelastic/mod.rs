#[cfg(test)]
mod test;

use super::super::M;
use crate::{
    constitutive::solid::{PlaneStrain, hyperviscoelastic::Hyperviscoelastic},
    domain::item::solid::hyperviscoelastic::HyperviscoelasticItem,
    fem::element::{
        Element, FiniteElement, FiniteElementError,
        planar::{Planar, PlanarElementNodalCoordinates},
        solid::hyperviscoelastic::helmholtz_free_energy,
    },
    math::Quantity,
    units::Energy,
};

impl<C, const G: usize, const N: usize, const O: usize> HyperviscoelasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Hyperviscoelastic,
    Self: FiniteElement<G, M, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        helmholtz_free_energy(self, constitutive_model, nodal_coordinates)
    }
}

impl<C, const G: usize, const N: usize, const O: usize> HyperviscoelasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Hyperviscoelastic,
    Self: FiniteElement<G, M, N, N>,
    Element<2, G, N, O>: FiniteElement<G, M, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        self.element
            .helmholtz_free_energy(constitutive_model, nodal_coordinates)
    }
}
