use crate::{
    constitutive::solid::hyperelastic::Hyperelastic,
    domain::item::solid::hyperelastic::HyperelasticItem,
    fem::element::{
        ElementNodalCoordinates, FiniteElementError,
        solid::{elastic::ElasticFiniteElement, hyperelastic::helmholtz_free_energy},
        surface::SurfaceElement,
    },
    math::Quantity,
    units::Energy,
};

impl<C, const G: usize, const N: usize, const O: usize> HyperelasticItem<C>
    for SurfaceElement<G, N, O>
where
    C: Hyperelastic,
    Self: ElasticFiniteElement<C, G, 2, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        helmholtz_free_energy(self, constitutive_model, nodal_coordinates)
    }
}
