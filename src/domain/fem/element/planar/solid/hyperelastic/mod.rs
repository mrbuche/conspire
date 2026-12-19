#[cfg(test)]
mod test;

use super::super::M;
use crate::{
    constitutive::solid::{PlaneStrain, hyperelastic::Hyperelastic},
    domain::item::solid::hyperelastic::HyperelasticItem,
    fem::element::{
        Element, FiniteElement, FiniteElementError, planar::PlanarElementNodalCoordinates,
        solid::hyperelastic::helmholtz_free_energy,
    },
    math::Quantity,
    units::Energy,
};

impl<C, const G: usize, const N: usize, const O: usize> HyperelasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Hyperelastic,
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
