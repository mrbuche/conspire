#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinates,
        mesh::{Connectivities, Connectivity, Mesh},
    },
    math::{Labels, Tensor, TensorVec},
};
use core::array::from_fn;
use std::sync::OnceLock;

impl<const D: usize> Mesh<D> {
    /// Takes out the nodes that no element has, and returns how many there were.
    ///
    /// The nodes that are left keep their order, and the elements, node labels and node sets
    /// have the new numbers of the nodes, with a node set that has none left taken out. The
    /// blocks, the labels of the blocks and of the elements, and the side sets are as they were.
    pub fn remove_unused_nodes(&mut self) -> usize {
        let mut used = vec![false; self.number_of_nodes()];
        self.iter()
            .flat_map(Connectivity::iter)
            .flatten()
            .for_each(|&node| used[node] = true);
        let removed = used.iter().filter(|&&used| !used).count();
        if removed == 0 {
            return 0;
        }
        let mut count = 0;
        let new: Vec<usize> = used
            .iter()
            .map(|&used| {
                count += usize::from(used);
                count - usize::from(used)
            })
            .collect();
        let mut coordinates = Coordinates::new();
        self.coordinates()
            .iter()
            .zip(&used)
            .filter(|&(_, &used)| used)
            .for_each(|(coordinate, _)| coordinates.push(coordinate.clone()));
        let node_labels = self.node_labels().map(|labels| {
            let labels = labels.iter().zip(&used).filter(|&(_, &used)| used);
            Labels::new(labels.map(|(&label, _)| label).collect(), count)
        });
        let node_sets = self
            .node_sets()
            .iter()
            .filter_map(|set| set.restrict(|node| used[node].then_some(new[node])))
            .collect::<Vec<_>>()
            .into();
        let blocks: Vec<Connectivity> = self
            .iter()
            .map(|block| {
                let elements: Vec<&[usize]> = block.iter().collect();
                let mut renumbered = subset(block, &elements, &mut |node| new[node]);
                if let Some(labels) = block.element_labels() {
                    renumbered.label_elements(labels.to_vec());
                }
                renumbered
            })
            .collect();
        let side_sets = self.side_sets().clone();
        self.connectivities = match self.block_labels() {
            Some(labels) => (blocks, labels.to_vec()).into(),
            None => blocks.into(),
        };
        self.coordinates = coordinates;
        self.node_labels = node_labels;
        self.node_sets = node_sets;
        self.nodes_elements = OnceLock::new();
        self.nodes_nodes = OnceLock::new();
        self.set_side_sets(side_sets);
        removed
    }
    pub(crate) fn retain_elements(
        &mut self,
        mut keep: impl FnMut(usize, &[usize], &Coordinates<D>) -> bool,
    ) {
        let coordinates = self.coordinates();
        let labels = self.block_labels().map(<[usize]>::to_vec);
        let mut remap = vec![usize::MAX; coordinates.len()];
        let mut new_coordinates = Coordinates::new();
        let mut id = |node: usize| {
            if remap[node] == usize::MAX {
                remap[node] = new_coordinates.len();
                new_coordinates.push(coordinates[node].clone())
            }
            remap[node]
        };
        let mut index = 0;
        let mut blocks = Vec::with_capacity(self.number_of_element_blocks());
        for block in self.iter() {
            let kept: Vec<&[usize]> = block
                .iter()
                .filter(|element| {
                    let keeping = keep(index, element, coordinates);
                    index += 1;
                    keeping
                })
                .collect();
            blocks.push(subset(block, &kept, &mut id))
        }
        let connectivities = match labels {
            Some(labels) => Connectivities::from((blocks, labels)),
            None => Connectivities::from(blocks),
        };
        *self = (connectivities, new_coordinates).into()
    }
}

pub(crate) fn subset(
    block: &Connectivity,
    kept: &[&[usize]],
    id: &mut impl FnMut(usize) -> usize,
) -> Connectivity {
    match block {
        Connectivity::Hexahedral(_) => Connectivity::Hexahedral(primitive::<8>(kept, id).into()),
        Connectivity::Pyramidal(_) => Connectivity::Pyramidal(primitive::<5>(kept, id).into()),
        Connectivity::Quadrilateral(_) => {
            Connectivity::Quadrilateral(primitive::<4>(kept, id).into())
        }
        Connectivity::Tetrahedral(_) => Connectivity::Tetrahedral(primitive::<4>(kept, id).into()),
        Connectivity::Triangular(_) => Connectivity::Triangular(primitive::<3>(kept, id).into()),
        Connectivity::Wedge(_) => Connectivity::Wedge(primitive::<6>(kept, id).into()),
        Connectivity::Polyhedral(c) => {
            Connectivity::Polyhedral(polytopal(c.faces_nodes(), kept, id).into())
        }
        Connectivity::Polygonal(c) => {
            Connectivity::Polygonal(polytopal(c.faces_nodes(), kept, id).into())
        }
    }
}

fn primitive<const N: usize>(
    kept: &[&[usize]],
    id: &mut impl FnMut(usize) -> usize,
) -> Vec<[usize; N]> {
    kept.iter()
        .map(|element| from_fn(|i| id(element[i])))
        .collect()
}

fn polytopal(
    faces_nodes: &[Vec<usize>],
    kept: &[&[usize]],
    id: &mut impl FnMut(usize) -> usize,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut faces = vec![usize::MAX; faces_nodes.len()];
    let mut new_faces_nodes = Vec::new();
    let elements_faces = kept
        .iter()
        .map(|element| {
            element
                .iter()
                .map(|&face| {
                    if faces[face] == usize::MAX {
                        faces[face] = new_faces_nodes.len();
                        new_faces_nodes
                            .push(faces_nodes[face].iter().map(|&node| id(node)).collect())
                    }
                    faces[face]
                })
                .collect()
        })
        .collect();
    (elements_faces, new_faces_nodes)
}
