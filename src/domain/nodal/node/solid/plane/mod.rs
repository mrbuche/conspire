#[cfg(test)]
mod test;

use super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, elastic::Elastic, hyperelastic::Hyperelastic},
    },
    domain::{
        NodalCoordinates, NodalVelocities,
        item::solid::{
            SolidItem,
            elastic::ElasticItem,
            hyperelastic::HyperelasticItem,
            plane::{deformation_gradient, deformation_gradient_rate},
        },
    },
    math::{Current, Quantity, Reference, Tensor, TensorArray, TensorRank1, TensorRank2},
    mechanics::{
        DeformationGradient, DeformationGradientRate, FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness,
    },
    units::{Energy, Force, ForcePerLength, ReciprocalLength, Volume},
};

type NodalForce = TensorRank1<2, Current, Force>;
type NodalStiffness = TensorRank2<2, Current, Current, ForcePerLength>;

impl SolidItem for Node<2> {
    type Coordinates = NodalCoordinates<2>;
    type Velocities = NodalVelocities<2>;
    type DeformationGradients = DeformationGradient;
    type DeformationGradientRates = DeformationGradientRate;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> DeformationGradient {
        deformation_gradient(
            &self
                .neighbors()
                .iter()
                .zip(self.gradient_vectors())
                .map(|(&neighbor, gradient_vector)| {
                    TensorRank2::from((&nodal_coordinates[neighbor], gradient_vector))
                })
                .sum(),
        )
    }
    fn deformation_gradient_rates(
        &self,
        _nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> DeformationGradientRate {
        deformation_gradient_rate(
            &self
                .neighbors()
                .iter()
                .zip(self.gradient_vectors())
                .map(|(&neighbor, gradient_vector)| {
                    TensorRank2::from((&nodal_velocities[neighbor], gradient_vector))
                })
                .sum(),
        )
    }
}

impl<C> ElasticItem<PlaneStrain<C>> for Node<2>
where
    C: Elastic,
{
    type Forces = Vec<NodalForce>;
    type Stiffnesses = Vec<Vec<NodalStiffness>>;
    type Error = ConstitutiveError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> Result<Vec<NodalForce>, ConstitutiveError> {
        let first_piola_kirchhoff_stress = constitutive_model
            .first_piola_kirchhoff_stress(&self.deformation_gradients(nodal_coordinates))?;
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
    ) -> Result<Vec<Vec<NodalStiffness>>, ConstitutiveError> {
        let first_piola_kirchhoff_tangent_stiffness = constitutive_model
            .first_piola_kirchhoff_tangent_stiffness(
                &self.deformation_gradients(nodal_coordinates),
            )?;
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        stiffness(
                            &first_piola_kirchhoff_tangent_stiffness,
                            gradient_vector_a,
                            gradient_vector_b,
                            self.volume,
                        )
                    })
                    .collect()
            })
            .collect())
    }
}

impl<C> HyperelasticItem<PlaneStrain<C>> for Node<2>
where
    C: Hyperelastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> Result<Quantity<Energy>, ConstitutiveError> {
        Ok(constitutive_model
            .helmholtz_free_energy_density(&self.deformation_gradients(nodal_coordinates))?
            * self.volume)
    }
}

fn force(
    stress: &FirstPiolaKirchhoffStress,
    gradient_vector: &TensorRank1<2, Reference, ReciprocalLength>,
    volume: Quantity<Volume>,
) -> TensorRank1<2, Current, Force> {
    let mut force = TensorRank1::zero();
    force
        .iter_mut()
        .zip(stress.iter())
        .for_each(|(force_i, stress_i)| {
            *force_i = stress_i
                .iter()
                .zip(gradient_vector)
                .map(|(stress_ij, gradient_vector_j)| stress_ij * gradient_vector_j)
                .sum::<Quantity<_>>()
                * volume
        });
    force
}

fn stiffness(
    tangent: &FirstPiolaKirchhoffTangentStiffness,
    gradient_vector_a: &TensorRank1<2, Reference, ReciprocalLength>,
    gradient_vector_b: &TensorRank1<2, Reference, ReciprocalLength>,
    volume: Quantity<Volume>,
) -> TensorRank2<2, Current, Current, ForcePerLength> {
    let mut stiffness = TensorRank2::zero();
    stiffness
        .iter_mut()
        .zip(tangent.iter())
        .for_each(|(stiffness_i, tangent_i)| {
            tangent_i
                .iter()
                .zip(gradient_vector_a)
                .for_each(|(tangent_ij, gradient_vector_a_j)| {
                    stiffness_i.iter_mut().zip(tangent_ij).for_each(
                        |(stiffness_ik, tangent_ijk)| {
                            *stiffness_ik += tangent_ijk
                                .iter()
                                .zip(gradient_vector_b)
                                .map(|(tangent_ijkl, gradient_vector_b_l)| {
                                    tangent_ijkl * gradient_vector_a_j * gradient_vector_b_l
                                })
                                .sum::<Quantity<_>>()
                                * volume
                        },
                    )
                })
        });
    stiffness
}
