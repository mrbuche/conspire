pub mod internal_variables;

use crate::domain::error::element::AtPoints;
use crate::{
    constitutive::{ConstitutiveError, solid::hyperelastic::Hyperelastic},
    domain::item::solid::{SolidItem, hyperelastic::HyperelasticItem},
    fem::element::{
        Element, ElementNodalCoordinates, FiniteElement, FiniteElementError,
        solid::elastic::ElasticFiniteElement, stabilized::StabilizedElement,
        surface::SurfaceElement,
    },
    math::{Quantity, Tensor},
    mechanics::DeformationGradientList,
    units::Energy,
};

pub trait HyperelasticFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    C: Hyperelastic,
    Self: ElasticFiniteElement<C, G, M, N, P> + HyperelasticItem<C>,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize>
    HyperelasticFiniteElement<C, G, M, N, P> for T
where
    C: Hyperelastic,
    T: ElasticFiniteElement<C, G, M, N, P> + HyperelasticItem<C>,
{
}

impl<C, const G: usize, const N: usize, const O: usize> HyperelasticItem<C> for Element<3, G, N, O>
where
    C: Hyperelastic,
    Self: ElasticFiniteElement<C, G, 3, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        helmholtz_free_energy(self, constitutive_model, nodal_coordinates)
    }
}

impl<C, const N: usize> HyperelasticItem<C> for StabilizedElement<N>
where
    C: Hyperelastic,
    Self: ElasticFiniteElement<C, 1, 3, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        Ok(
            helmholtz_free_energy(self, constitutive_model, nodal_coordinates)?
                + self.hourglass_helmholtz_free_energy(
                    constitutive_model.shear_modulus(),
                    nodal_coordinates,
                ),
        )
    }
}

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
    C: Hyperelastic,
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
