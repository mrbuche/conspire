#[cfg(test)]
mod test;

use super::{NONE, Tetrahedra};
use crate::geometry::mesh::{Connectivity, Mesh};
use std::sync::OnceLock;

impl Tetrahedra {
    /// Puts the tetrahedra in a mesh in place of its elements, each in the block it is of and
    /// with its label, those of a block in the order of their slots, and gives the side sets
    /// the new numbers of the elements that they name, which are not among those changed since
    /// they were frozen.
    pub(in super::super) fn rebuild(&self, mesh: &mut Mesh<3>) {
        let mut slots = vec![Vec::new(); mesh.number_of_element_blocks()];
        for slot in self.slots() {
            slots[self.blocks[slot]].push(slot);
        }
        let mut element = vec![NONE; self.nodes.len()];
        let mut next = 0;
        let blocks: Vec<Connectivity> = slots
            .iter()
            .enumerate()
            .map(|(index, slots)| {
                for &slot in slots {
                    element[slot] = next;
                    next += 1;
                }
                let corners: Vec<[usize; 4]> = slots.iter().map(|&slot| self.nodes[slot]).collect();
                let mut block = Connectivity::Tetrahedral(corners.into());
                if self.labeled[index] && !slots.is_empty() {
                    block.label_elements(slots.iter().map(|&slot| self.labels[slot]).collect());
                }
                block
            })
            .collect();
        let original = mesh.number_of_elements();
        let side_sets = mesh
            .side_sets()
            .iter()
            .filter_map(|set| {
                set.restrict(|(slot, face)| match element.get(slot) {
                    Some(&new) if slot < original => (new != NONE).then_some((new, face)),
                    _ => Some((slot, face)),
                })
            })
            .collect::<Vec<_>>();
        mesh.connectivities = match mesh.block_labels() {
            Some(labels) => (blocks, labels.to_vec()).into(),
            None => blocks.into(),
        };
        mesh.side_sets = side_sets.into();
        mesh.nodes_elements = OnceLock::new();
        mesh.nodes_nodes = OnceLock::new();
    }
}
