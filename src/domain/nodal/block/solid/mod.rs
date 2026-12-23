pub mod density;
pub mod elastic_plastic;
pub mod mass;
pub(crate) mod rate;
pub mod volume;

use super::Block;
use crate::domain::{item::solid::SolidItem, nodal::node::Node};
use crate::{
    domain::{NodalCoordinates, NodalVelocities, block::solid::SolidItems},
    mechanics::{DeformationGradient, DeformationGradientRate},
};

use crate::domain::solid::SolidElements;

impl<C, R, const D: usize> SolidItems<D> for Block<C, R, D>
where
    Node<D>: SolidItem<Coordinates = NodalCoordinates<D>, Velocities = NodalVelocities<D>>,
{
    type Model = C;
    type Item = Node<D>;
    fn model(&self) -> &C {
        &self.constitutive_model
    }
    fn item(&self, item: usize) -> &Node<D> {
        &self.nodes[item]
    }
    fn with_coordinates<T>(
        &self,
        _item: usize,
        nodal_coordinates: &NodalCoordinates<D>,
        function: impl FnOnce(&NodalCoordinates<D>) -> T,
    ) -> T {
        function(nodal_coordinates)
    }
    fn with_coordinates_and_velocities<T>(
        &self,
        _item: usize,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        function: impl FnOnce(&NodalCoordinates<D>, &NodalVelocities<D>) -> T,
    ) -> T {
        function(nodal_coordinates, nodal_velocities)
    }
}

impl<C, R, const D: usize> SolidElements<D> for Block<C, R, D>
where
    Node<D>: SolidItem<
            Coordinates = NodalCoordinates<D>,
            Velocities = NodalVelocities<D>,
            DeformationGradients = DeformationGradient,
            DeformationGradientRates = DeformationGradientRate,
        >,
{
    type DeformationGradients = DeformationGradient;
    type DeformationGradientRates = DeformationGradientRate;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Vec<Self::DeformationGradients> {
        self.nodes
            .iter()
            .map(|node| node.deformation_gradients(nodal_coordinates))
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
    ) -> Vec<Self::DeformationGradientRates> {
        self.nodes
            .iter()
            .map(|node| node.deformation_gradient_rates(nodal_coordinates, nodal_velocities))
            .collect()
    }
}
