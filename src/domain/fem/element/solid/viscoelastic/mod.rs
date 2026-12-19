use crate::domain::item::solid::viscoelastic::ViscoelasticItem;

use crate::domain::error::element::AtPoints;
use crate::domain::item::solid::projection::{dampings, forces, stiffnesses};
use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    fem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, FiniteElement,
        FiniteElementError, GradientVectors,
        solid::{
            ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid,
            SolidFiniteElement, SolidItem,
        },
    },
    math::Tensor,
    mechanics::{
        FirstPiolaKirchhoffRateTangentStiffnessList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
};

pub trait ViscoelasticFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    C: Viscoelastic,
    Self: SolidFiniteElement<G, M, N, P>
        + ViscoelasticItem<
            C,
            Forces = ElementNodalForcesSolid<N>,
            Stiffnesses = ElementNodalStiffnessesSolid<N>,
            Dampings = ElementNodalDampingsSolid<N>,
            Error = FiniteElementError,
        >,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize>
    ViscoelasticFiniteElement<C, G, M, N, P> for T
where
    C: Viscoelastic,
    T: SolidFiniteElement<G, M, N, P>
        + ViscoelasticItem<
            C,
            Forces = ElementNodalForcesSolid<N>,
            Stiffnesses = ElementNodalStiffnessesSolid<N>,
            Dampings = ElementNodalDampingsSolid<N>,
            Error = FiniteElementError,
        >,
{
}

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<C> for Element<3, G, N, O>
where
    C: Viscoelastic,
    Self: SolidFiniteElement<G, 3, N, N>,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Dampings = ElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<ElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces(
            self,
            constitutive_model,
            self.gradient_vectors(),
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<ElementNodalStiffnessesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_tangent_stiffnesses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                    deformation_gradient,
                    deformation_gradient_rate,
                )
            })
            .collect_at_points::<FirstPiolaKirchhoffTangentStiffnessList<G>>()?;
        Ok(stiffnesses(
            &first_piola_kirchhoff_tangent_stiffnesses,
            self.gradient_vectors(),
            self.integration_weights(),
        ))
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<ElementNodalDampingsSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_rate_tangent_stiffnesses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                    deformation_gradient,
                    deformation_gradient_rate,
                )
            })
            .collect_at_points::<FirstPiolaKirchhoffRateTangentStiffnessList<G>>()?;
        Ok(dampings(
            &first_piola_kirchhoff_rate_tangent_stiffnesses,
            self.gradient_vectors(),
            self.integration_weights(),
        ))
    }
}

pub(crate) fn nodal_forces<C, F, const G: usize, const M: usize, const N: usize, const P: usize>(
    element: &F,
    constitutive_model: &C,
    gradient_vectors: &GradientVectors<3, G, N>,
    nodal_coordinates: &ElementNodalCoordinates<N>,
    nodal_velocities: &ElementNodalVelocities<N>,
) -> Result<ElementNodalForcesSolid<N>, FiniteElementError>
where
    C: Viscoelastic,
    F: SolidFiniteElement<G, M, N, P>,
{
    let first_piola_kirchhoff_stresses = element
        .deformation_gradients(nodal_coordinates)
        .iter()
        .zip(
            element
                .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                .iter(),
        )
        .map(|(deformation_gradient, deformation_gradient_rate)| {
            constitutive_model
                .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
        })
        .collect_at_points::<FirstPiolaKirchhoffStressList<G>>()?;
    Ok(forces(
        &first_piola_kirchhoff_stresses,
        gradient_vectors,
        element.integration_weights(),
    ))
}
