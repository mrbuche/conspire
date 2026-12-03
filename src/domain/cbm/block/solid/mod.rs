pub mod elastic_plastic;
pub mod elastic_viscoplastic;
pub mod hyperelastic_plastic;
pub mod hyperelastic_viscoplastic;

use super::Block;
use crate::cbm::node::{Node, solid::SolidElement};
use crate::{
    domain::{NodalCoordinates, NodalVelocities, block::solid::SolidItems},
    mechanics::{DeformationGradient, DeformationGradientRate},
};

pub use crate::domain::solid::SolidElements;

impl<C, R> SolidItems for Block<C, R> {
    type Model = C;
    type Item = Node;
    fn model(&self) -> &C {
        &self.constitutive_model
    }
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
    fn with_coordinates<T>(
        &self,
        _item: usize,
        nodal_coordinates: &NodalCoordinates<3>,
        function: impl FnOnce(&NodalCoordinates<3>) -> T,
    ) -> T {
        function(nodal_coordinates)
    }
    fn with_coordinates_and_velocities<T>(
        &self,
        _item: usize,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
        function: impl FnOnce(&NodalCoordinates<3>, &NodalVelocities<3>) -> T,
    ) -> T {
        function(nodal_coordinates, nodal_velocities)
    }
}

impl<C, R> SolidElements for Block<C, R> {
    type DeformationGradients = DeformationGradient;
    type DeformationGradientRates = DeformationGradientRate;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Vec<Self::DeformationGradients> {
        self.nodes
            .iter()
            .map(|node| node.deformation_gradients(nodal_coordinates))
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
    ) -> Vec<Self::DeformationGradientRates> {
        self.nodes
            .iter()
            .map(|node| node.deformation_gradient_rates(nodal_coordinates, nodal_velocities))
            .collect()
    }
}
