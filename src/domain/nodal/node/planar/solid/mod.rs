#[cfg(test)]
mod test;

mod elastic;
mod elastic_hyperviscous;
mod hyperelastic;
mod hyperviscoelastic;
mod viscoelastic;

use super::super::Node;
use crate::{
    domain::{
        NodalCoordinates, NodalVelocities,
        item::solid::{
            SolidItem,
            embed::{deformation_gradient, deformation_gradient_rate},
        },
    },
    math::TensorRank2,
    mechanics::{DeformationGradient, DeformationGradientRate},
};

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
