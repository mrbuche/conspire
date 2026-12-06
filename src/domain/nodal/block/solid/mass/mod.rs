use crate::domain::nodal::block::{Block, solid::density::Densities};
use crate::domain::nodal::node::Node;
use crate::{
    domain::{NodalReferenceCoordinates, block::lumped::LumpedItems},
    math::Quantity,
    units::{Density, Mass},
};

impl<C, R, const D: usize> LumpedItems<Density, D> for Block<C, R, D>
where
    R: Densities,
{
    type Lump = Quantity<Mass>;
    type Item = Node<D>;
    fn item(&self, item: usize) -> &Node<D> {
        &self.nodes[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<Density> {
        self.density.at(item)
    }
    fn lumps_of(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
    ) -> Vec<Quantity<Mass>> {
        self.shared_lumps::<Density>(item, reference_coordinates)
    }
}

impl<C, R, const D: usize> Block<C, R, D>
where
    R: Densities,
{
    pub fn mass(&self) -> Quantity<Mass> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| self.density.at(index) * node.volume())
            .sum()
    }
}
