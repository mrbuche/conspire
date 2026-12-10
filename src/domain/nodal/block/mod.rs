mod diffusion;
#[cfg(test)]
mod electrical;
pub mod solid;
#[cfg(all(test, feature = "cbm"))]
mod test;
pub mod thermal;
pub mod time_scale;

use crate::domain::density::NoDensity;
use crate::{
    domain::{
        NodalReferenceCoordinates,
        block::{
            Items,
            lumped::{LumpedItems, ReferenceItems},
        },
        item::lumped::LumpedItem,
        nodal::node::Node,
    },
    math::Scalar,
    mechanics::ReferenceCoordinate,
};
use core::{
    fmt::{self, Debug, Formatter},
    ops::Div,
};

pub struct Block<C, R = NoDensity, const D: usize = 3> {
    constitutive_model: C,
    nodes: Vec<Node<D>>,
    density: R,
}

impl<C, R, const D: usize> Block<C, R, D> {
    pub(crate) fn new(constitutive_model: C, nodes: Vec<Node<D>>, density: R) -> Self {
        Self {
            constitutive_model,
            nodes,
            density,
        }
    }
}

impl<C, R, const D: usize> Block<C, R, D> {
    pub(crate) fn shared_lumps<Q>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
    ) -> Vec<<Self as LumpedItems<Q, D>>::Lump>
    where
        Self: LumpedItems<Q, D>,
        <Self as LumpedItems<Q, D>>::Lump: Div<Scalar, Output = <Self as LumpedItems<Q, D>>::Lump>,
    {
        self.nodes_of(item)
            .iter()
            .map(|&neighbor| {
                self.own_lump(neighbor, reference_coordinates)
                    / self.nodes[neighbor].neighbors().len() as Scalar
            })
            .collect()
    }
    pub(crate) fn own_lump<Q>(
        &self,
        node: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
    ) -> <Self as LumpedItems<Q, D>>::Lump
    where
        Self: LumpedItems<Q, D>,
    {
        self.with_reference_coordinates(node, reference_coordinates, |coordinates| {
            LumpedItems::item(self, node)
                .nodal_lumped(&LumpedItems::properties_of(self, node), coordinates)[0]
        })
    }
}

impl<C, R, const D: usize> Debug for Block<C, R, D> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Block {{ {} particles }}", self.nodes.len())
    }
}

impl<C, R, const D: usize> ReferenceItems<D> for Block<C, R, D> {
    type Coordinates = ReferenceCoordinate<D>;
    fn with_reference_coordinates<T>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        function: impl FnOnce(&ReferenceCoordinate<D>) -> T,
    ) -> T {
        function(&reference_coordinates[item])
    }
    fn lumped_nodes_of(&self, item: usize) -> impl AsRef<[usize]> {
        [item]
    }
}

impl<C, R, const D: usize> Items for Block<C, R, D> {
    fn number_of_items(&self) -> usize {
        self.nodes.len()
    }
    fn nodes_of(&self, item: usize) -> &[usize] {
        self.nodes[item].neighbors()
    }
}
