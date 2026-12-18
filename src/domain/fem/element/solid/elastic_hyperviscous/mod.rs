use crate::domain::item::solid::elastic_hyperviscous::ElasticHyperviscousItem;

use crate::domain::error::element::AtPoints;
use crate::{
    constitutive::{ConstitutiveError, solid::elastic_hyperviscous::ElasticHyperviscous},
    domain::item::solid::SolidItem,
    fem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, FiniteElement,
        FiniteElementError, solid::viscoelastic::ViscoelasticFiniteElement,
        surface::SurfaceElement,
    },
    math::{Quantity, Tensor},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::Power,
};

pub trait ElasticHyperviscousFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    C: ElasticHyperviscous,
    Self: ViscoelasticFiniteElement<C, G, M, N, P> + ElasticHyperviscousItem<C>,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize>
    ElasticHyperviscousFiniteElement<C, G, M, N, P> for T
where
    C: ElasticHyperviscous,
    T: ViscoelasticFiniteElement<C, G, M, N, P> + ElasticHyperviscousItem<C>,
{
}

impl<C, const G: usize, const N: usize, const O: usize> ElasticHyperviscousItem<C>
    for Element<3, G, N, O>
where
    C: ElasticHyperviscous,
    Self: ViscoelasticFiniteElement<C, G, 3, N, N>,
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

pub(crate) fn viscous_dissipation<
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
    nodal_velocities: &F::Velocities,
) -> Result<Quantity<Power>, FiniteElementError>
where
    C: ElasticHyperviscous,
    F: FiniteElement<G, M, N, P>
        + SolidItem<
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
    element
        .deformation_gradients(nodal_coordinates)
        .iter()
        .zip(
            element
                .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                .iter()
                .zip(element.integration_weights()),
        )
        .map(
            |(deformation_gradient, (deformation_gradient_rate, integration_weight))| {
                Ok::<_, ConstitutiveError>(
                    constitutive_model
                        .viscous_dissipation(deformation_gradient, deformation_gradient_rate)?
                        * integration_weight,
                )
            },
        )
        .sum_at_points()
        .map_err(Into::into)
}

pub(crate) fn dissipation_potential<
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
    nodal_velocities: &F::Velocities,
) -> Result<Quantity<Power>, FiniteElementError>
where
    C: ElasticHyperviscous,
    F: FiniteElement<G, M, N, P>
        + SolidItem<
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
    element
        .deformation_gradients(nodal_coordinates)
        .iter()
        .zip(
            element
                .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                .iter()
                .zip(element.integration_weights()),
        )
        .map(
            |(deformation_gradient, (deformation_gradient_rate, integration_weight))| {
                Ok::<_, ConstitutiveError>(
                    constitutive_model
                        .dissipation_potential(deformation_gradient, deformation_gradient_rate)?
                        * integration_weight,
                )
            },
        )
        .sum_at_points()
        .map_err(Into::into)
}
