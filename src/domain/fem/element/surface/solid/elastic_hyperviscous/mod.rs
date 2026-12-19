use crate::{
    constitutive::solid::elastic_hyperviscous::ElasticHyperviscous,
    domain::item::solid::elastic_hyperviscous::ElasticHyperviscousItem,
    fem::element::{
        ElementNodalCoordinates, ElementNodalVelocities, FiniteElementError,
        solid::{
            elastic_hyperviscous::{dissipation_potential, viscous_dissipation},
            viscoelastic::ViscoelasticFiniteElement,
        },
        surface::SurfaceElement,
    },
    math::Quantity,
    units::Power,
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticHyperviscousItem<C>
    for SurfaceElement<G, N, O>
where
    C: ElasticHyperviscous,
    Self: ViscoelasticFiniteElement<C, G, 2, N, N>,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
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
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        dissipation_potential(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}
