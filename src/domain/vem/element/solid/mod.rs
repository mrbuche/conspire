pub mod elastic;
pub mod elastic_hyperviscous;
pub mod elastic_plastic;
pub mod elastic_viscoplastic;
pub mod hyperelastic;
pub mod hyperelastic_plastic;
pub mod hyperelastic_viscoplastic;
pub mod hyperviscoelastic;
pub mod viscoelastic;

use crate::{
    math::{ContractSecondFourthWithFirst, Tensor},
    mechanics::{
        Dampings, DeformationGradient, DeformationGradientRate, DeformationGradientRates,
        DeformationGradients, FirstPiolaKirchhoffRateTangentStiffnesses,
        FirstPiolaKirchhoffStresses, FirstPiolaKirchhoffTangentStiffnesses, Forces, Stiffnesses,
    },
    vem::element::{Element, ElementNodalCoordinates, ElementNodalVelocities, VirtualElement},
};

pub use crate::domain::block::element::solid::SolidElement;

pub type ElementNodalDampingsSolid = Dampings;
pub type ElementNodalForcesSolid = Forces;
pub type ElementNodalStiffnessesSolid = Stiffnesses;

pub trait SolidVirtualElement
where
    Self: VirtualElement
        + SolidElement<
            Coordinates = ElementNodalCoordinates,
            Velocities = ElementNodalVelocities,
            DeformationGradients = DeformationGradients,
            DeformationGradientRates = DeformationGradientRates,
        >,
{
}

impl<T> SolidVirtualElement for T where
    T: VirtualElement
        + SolidElement<
            Coordinates = ElementNodalCoordinates,
            Velocities = ElementNodalVelocities,
            DeformationGradients = DeformationGradients,
            DeformationGradientRates = DeformationGradientRates,
        >
{
}

impl SolidElement for Element
where
    Self: VirtualElement,
{
    type Coordinates = ElementNodalCoordinates;
    type Velocities = ElementNodalVelocities;
    type DeformationGradients = DeformationGradients;
    type DeformationGradientRates = DeformationGradientRates;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> DeformationGradients {
        self.gradient_vectors()
            .iter()
            .map(|gradient_vectors| {
                nodal_coordinates
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_coordinate, gradient_vector)| {
                        DeformationGradient::from((nodal_coordinate, gradient_vector))
                    })
                    .sum()
            })
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        _: &ElementNodalCoordinates,
        nodal_velocities: &ElementNodalVelocities,
    ) -> DeformationGradientRates {
        self.gradient_vectors()
            .iter()
            .map(|gradient_vectors| {
                nodal_velocities
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_velocity, gradient_vector)| {
                        DeformationGradientRate::from((nodal_velocity, gradient_vector))
                    })
                    .sum()
            })
            .collect()
    }
}

impl Element {
    pub(super) fn projected_forces(&self, stresses: FirstPiolaKirchhoffStresses) -> Forces {
        stresses
            .iter()
            .zip(
                self.gradient_vectors()
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(
                |(first_piola_kirchhoff_stress, (gradient_vectors, integration_weight))| {
                    gradient_vectors
                        .iter()
                        .map(|gradient_vector| {
                            (first_piola_kirchhoff_stress * gradient_vector) * integration_weight
                        })
                        .collect()
                },
            )
            .sum()
    }
    pub(super) fn projected_stiffnesses(
        &self,
        tangents: FirstPiolaKirchhoffTangentStiffnesses,
    ) -> Stiffnesses {
        tangents
            .iter()
            .zip(
                self.gradient_vectors()
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(|(tangent, (gradient_vectors, integration_weight))| {
                gradient_vectors
                    .iter()
                    .map(|gradient_vector_a| {
                        gradient_vectors
                            .iter()
                            .map(|gradient_vector_b| {
                                tangent.contract_second_fourth_with_first(
                                    gradient_vector_a,
                                    gradient_vector_b,
                                ) * integration_weight
                            })
                            .collect()
                    })
                    .collect()
            })
            .sum()
    }
    pub(super) fn projected_dampings(
        &self,
        tangents: FirstPiolaKirchhoffRateTangentStiffnesses,
    ) -> Dampings {
        tangents
            .iter()
            .zip(
                self.gradient_vectors()
                    .iter()
                    .zip(self.integration_weights()),
            )
            .map(|(tangent, (gradient_vectors, integration_weight))| {
                gradient_vectors
                    .iter()
                    .map(|gradient_vector_a| {
                        gradient_vectors
                            .iter()
                            .map(|gradient_vector_b| {
                                tangent.contract_second_fourth_with_first(
                                    gradient_vector_a,
                                    gradient_vector_b,
                                ) * integration_weight
                            })
                            .collect()
                    })
                    .collect()
            })
            .sum()
    }
}
