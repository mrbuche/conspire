use crate::{
    constitutive::solid::hyperviscoelastic::Hyperviscoelastic,
    domain::item::solid::hyperviscoelastic::HyperviscoelasticItem,
    fem::element::{
        ElementNodalCoordinates, FiniteElementError,
        solid::{
            elastic_hyperviscous::ElasticHyperviscousFiniteElement,
            hyperviscoelastic::helmholtz_free_energy,
        },
        surface::SurfaceElement,
    },
    math::Quantity,
    units::Energy,
};

impl<C, const G: usize, const N: usize, const O: usize> HyperviscoelasticItem<C>
    for SurfaceElement<G, N, O>
where
    C: Hyperviscoelastic,
    Self: ElasticHyperviscousFiniteElement<C, G, 2, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        helmholtz_free_energy(self, constitutive_model, nodal_coordinates)
    }
}
