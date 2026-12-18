#[cfg(test)]
mod test;

use super::super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, viscoelastic::Viscoelastic},
    },
    domain::{
        NodalCoordinates, NodalVelocities,
        item::solid::{
            SolidItem,
            projection::{force, restrict},
            viscoelastic::ViscoelasticItem,
        },
    },
    math::{ContractSecondFourthWithFirst, Current, TensorRank1, TensorRank2},
    units::{Force, ForcePerLength, ForcePerVelocity},
};

type NodalForce = TensorRank1<2, Current, Force>;
type NodalStiffness = TensorRank2<2, Current, Current, ForcePerLength>;
type NodalDamping = TensorRank2<2, Current, Current, ForcePerVelocity>;

impl<C> ViscoelasticItem<PlaneStrain<C>> for Node<2>
where
    C: Viscoelastic,
{
    type Forces = Vec<NodalForce>;
    type Stiffnesses = Vec<Vec<NodalStiffness>>;
    type Dampings = Vec<Vec<NodalDamping>>;
    type Error = ConstitutiveError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Vec<NodalForce>, ConstitutiveError> {
        let first_piola_kirchhoff_stress = constitutive_model.first_piola_kirchhoff_stress(
            &self.deformation_gradients(nodal_coordinates),
            &self.deformation_gradient_rates(nodal_coordinates, nodal_velocities),
        )?;
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector| {
                force(&first_piola_kirchhoff_stress, gradient_vector, self.volume)
            })
            .collect())
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Vec<Vec<NodalStiffness>>, ConstitutiveError> {
        let first_piola_kirchhoff_tangent_stiffness =
            restrict::<2, _>(&constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &self.deformation_gradients(nodal_coordinates),
                &self.deformation_gradient_rates(nodal_coordinates, nodal_velocities),
            )?);
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        first_piola_kirchhoff_tangent_stiffness
                            .contract_second_fourth_with_first(gradient_vector_a, gradient_vector_b)
                            * self.volume
                    })
                    .collect()
            })
            .collect())
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Vec<Vec<NodalDamping>>, ConstitutiveError> {
        let first_piola_kirchhoff_rate_tangent_stiffness = restrict::<2, _>(
            &constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                &self.deformation_gradients(nodal_coordinates),
                &self.deformation_gradient_rates(nodal_coordinates, nodal_velocities),
            )?,
        );
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        first_piola_kirchhoff_rate_tangent_stiffness
                            .contract_second_fourth_with_first(gradient_vector_a, gradient_vector_b)
                            * self.volume
                    })
                    .collect()
            })
            .collect())
    }
}
