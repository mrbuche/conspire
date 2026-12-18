use crate::domain::item::solid::hyperviscoelastic::HyperviscoelasticItem;

use crate::domain::error::element::AtPoints;
use crate::{
    constitutive::{ConstitutiveError, solid::hyperviscoelastic::Hyperviscoelastic},
    domain::item::solid::SolidItem,
    fem::element::{
        Element, ElementNodalCoordinates, FiniteElement, FiniteElementError,
        solid::elastic_hyperviscous::ElasticHyperviscousFiniteElement, surface::SurfaceElement,
    },
    math::{Quantity, Tensor},
    mechanics::DeformationGradientList,
    units::Energy,
};

pub trait HyperviscoelasticFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    C: Hyperviscoelastic,
    Self: ElasticHyperviscousFiniteElement<C, G, M, N, P> + HyperviscoelasticItem<C>,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize>
    HyperviscoelasticFiniteElement<C, G, M, N, P> for T
where
    C: Hyperviscoelastic,
    T: ElasticHyperviscousFiniteElement<C, G, M, N, P> + HyperviscoelasticItem<C>,
{
}

impl<C, const G: usize, const N: usize, const O: usize> HyperviscoelasticItem<C>
    for Element<3, G, N, O>
where
    C: Hyperviscoelastic,
    Self: ElasticHyperviscousFiniteElement<C, G, 3, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        helmholtz_free_energy(self, constitutive_model, nodal_coordinates)
    }
}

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

pub(crate) fn helmholtz_free_energy<
    C,
    F,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
>(
    element: &F,
    constitutive_model: &C,
    nodal_coordinates: &F::Coordinates,
) -> Result<Quantity<Energy>, FiniteElementError>
where
    C: Hyperviscoelastic,
    F: FiniteElement<G, M, N, P> + SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    element
        .deformation_gradients(nodal_coordinates)
        .iter()
        .zip(element.integration_weights())
        .map(|(deformation_gradient, integration_weight)| {
            Ok::<_, ConstitutiveError>(
                constitutive_model.helmholtz_free_energy_density(deformation_gradient)?
                    * integration_weight,
            )
        })
        .sum_at_points()
        .map_err(Into::into)
}
