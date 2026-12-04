use crate::cbm::block::{Block, solid::density::Densities};
use crate::cbm::node::{Node, solid::mass::NodalMass};
use crate::{
    domain::{block::lumped::LumpedItems, element::lumped::LumpedElement},
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{Density, Mass},
};

impl<C, R> LumpedItems<Density> for Block<C, R>
where
    Node: LumpedElement<Density, Coordinates = ReferenceCoordinate, Properties = Quantity<Density>>,
    R: Densities,
{
    type Item = Node;
    fn item(&self, item: usize) -> &Node {
        &self.nodes[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<Density> {
        self.density.at(item)
    }
}

impl<C, R> Block<C, R>
where
    R: Densities,
{
    pub fn mass(&self) -> Quantity<Mass> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| node.nodal_mass(self.density.at(index)))
            .sum()
    }
}
