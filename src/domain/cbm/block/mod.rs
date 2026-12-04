mod diffusion;
#[cfg(test)]
mod electrical;
pub mod solid;
#[cfg(test)]
mod test;
pub mod thermal;
pub mod time_scale;

use crate::cbm::node::{Node, Weighting};
use crate::{
    domain::{
        NodalReferenceCoordinates,
        block::{
            Items,
            lumped::{LumpedItems, ReferenceItems},
        },
        element::lumped::LumpedElement,
    },
    geometry::mesh::PrimitiveConnectivity,
    math::Scalar,
    mechanics::ReferenceCoordinate,
};
use core::{
    fmt::{self, Debug, Formatter},
    ops::Div,
};
use solid::density::NoDensity;

pub struct Block<C, R = NoDensity> {
    constitutive_model: C,
    connectivity: PrimitiveConnectivity<3, 4>,
    nodes: Vec<Node>,
    density: R,
}

impl<C, R> Block<C, R> {
    /// What each neighbor of a node has of its own lump, shared among the nodes it is stiff
    /// across: the lump of the neighbor, over the number of its neighbors.
    pub(crate) fn shared_lumps<Q>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<3>,
    ) -> Vec<<Self as LumpedItems<Q>>::Lump>
    where
        Self: LumpedItems<Q>,
        <Self as LumpedItems<Q>>::Lump: Div<Scalar, Output = <Self as LumpedItems<Q>>::Lump>,
    {
        self.nodes_of(item)
            .iter()
            .map(|&neighbor| {
                let lumped = self.with_reference_coordinates(
                    neighbor,
                    reference_coordinates,
                    |coordinates| {
                        LumpedItems::item(self, neighbor)
                            .nodal_lumped(&LumpedItems::properties_of(self, neighbor), coordinates)
                    },
                );
                lumped[0] / self.nodes[neighbor].neighbors().len() as Scalar
            })
            .collect()
    }
}

impl<C, R> Debug for Block<C, R> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Block {{ {} particles }}", self.nodes.len())
    }
}

impl<C>
    From<(
        C,
        PrimitiveConnectivity<3, 4>,
        &NodalReferenceCoordinates<3>,
    )> for Block<C>
{
    fn from(
        (constitutive_model, connectivity, reference_coordinates): (
            C,
            PrimitiveConnectivity<3, 4>,
            &NodalReferenceCoordinates<3>,
        ),
    ) -> Self {
        (
            constitutive_model,
            connectivity,
            reference_coordinates,
            Weighting::default(),
        )
            .into()
    }
}

impl<C>
    From<(
        C,
        PrimitiveConnectivity<3, 4>,
        &NodalReferenceCoordinates<3>,
        Weighting,
    )> for Block<C>
{
    fn from(
        (constitutive_model, connectivity, reference_coordinates, weighting): (
            C,
            PrimitiveConnectivity<3, 4>,
            &NodalReferenceCoordinates<3>,
            Weighting,
        ),
    ) -> Self {
        let nodes = Node::vec_from(&connectivity, reference_coordinates, weighting);
        Self {
            constitutive_model,
            connectivity,
            nodes,
            density: NoDensity,
        }
    }
}

impl<C, R> ReferenceItems for Block<C, R> {
    type Coordinates = ReferenceCoordinate;
    fn with_reference_coordinates<T>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        function: impl FnOnce(&ReferenceCoordinate) -> T,
    ) -> T {
        function(&reference_coordinates[item])
    }
    /// A node stands for itself: its lumped value goes to the node, not to its neighbors.
    fn lumped_nodes_of(&self, item: usize) -> impl AsRef<[usize]> {
        [item]
    }
}

impl<C, R> Items for Block<C, R> {
    fn number_of_items(&self) -> usize {
        self.nodes.len()
    }
    fn nodes_of(&self, item: usize) -> &[usize] {
        self.nodes[item].neighbors()
    }
}
