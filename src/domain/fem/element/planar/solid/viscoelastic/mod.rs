#[cfg(test)]
mod test;

use super::{
    PlanarElementNodalDampingsSolid, PlanarElementNodalForcesSolid,
    PlanarElementNodalStiffnessesSolid,
};
use crate::{
    constitutive::solid::{PlaneStrain, viscoelastic::Viscoelastic},
    domain::{
        error::element::AtPoints,
        item::solid::{
            SolidItem,
            projection::{dampings, forces, stiffnesses},
            viscoelastic::ViscoelasticItem,
        },
    },
    fem::element::{
        Element, FiniteElementError,
        planar::{Planar, PlanarElementNodalCoordinates, PlanarElementNodalVelocities},
    },
    math::Tensor,
    mechanics::{
        FirstPiolaKirchhoffRateTangentStiffnessList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
};

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Viscoelastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Dampings = PlanarElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(
                self.deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                constitutive_model
                    .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
            })
            .collect_at_points::<FirstPiolaKirchhoffStressList<G>>()?;
        Ok(forces(
            &first_piola_kirchhoff_stresses,
            &self.gradient_vectors,
            &self.integration_weights,
        ))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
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
            &self.gradient_vectors,
            &self.integration_weights,
        ))
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalDampingsSolid<N>, FiniteElementError> {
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
            &self.gradient_vectors,
            &self.integration_weights,
        ))
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Viscoelastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Dampings = PlanarElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        self.element
            .nodal_forces(constitutive_model, nodal_coordinates, nodal_velocities)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        self.element
            .nodal_stiffnesses(constitutive_model, nodal_coordinates, nodal_velocities)
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalDampingsSolid<N>, FiniteElementError> {
        self.element
            .nodal_dampings(constitutive_model, nodal_coordinates, nodal_velocities)
    }
}
