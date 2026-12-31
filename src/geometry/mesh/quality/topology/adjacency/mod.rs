#[cfg(test)]
mod test;

mod rebuild;
mod replace;
mod winding;

use crate::{
    geometry::mesh::{Connectivity, Mesh, MeshError},
    hash::{FxHashMap, FxHashSet},
};
use std::collections::hash_map::Entry;

/// What a face has on its other side when it is on the boundary.
pub(super) const NONE: usize = usize::MAX;

const DEAD: usize = usize::MAX - 1;

/// Tetrahedra that can be taken out and put back, each knowing the tetrahedron across each face.
///
/// A tetrahedron stays in its place, its slot, for as long as it is there, and a slot that is
/// freed is used again by the next tetrahedron put in.
///
/// Each is in the block of the mesh it came from, and has the label that it had in it, if the
/// block has labels, which are the numbers of the elements and are all different, and a
/// tetrahedron can be frozen, which is to be left as it is.
pub(super) struct Tetrahedra {
    /// The nodes of each slot.
    nodes: Vec<[usize; 4]>,
    /// The slot across the face opposite each node of each slot, if there is one.
    neighbors: Vec<[usize; 4]>,
    /// Whether tetrahedra that are inverted or flat can be told apart, and so taken out.
    repairable: bool,
    /// The faces that there are, so that none is put in twice.
    faces: FxHashSet<[usize; 3]>,
    /// The slots that are empty, to be used again.
    free: Vec<usize>,
    /// The block of each slot.
    blocks: Vec<usize>,
    /// The label of each slot, which is of no use if its block has no labels.
    labels: Vec<usize>,
    /// Whether each block has labels.
    labeled: Vec<bool>,
    /// The label that the next tetrahedron that needs one is given, which is above all others.
    next_label: usize,
    /// Whether each slot is to be left as it is.
    frozen: Vec<bool>,
}

impl Tetrahedra {
    /// The tetrahedra of a mesh, which must meet face to face, in the order of its elements, with
    /// those that a side set names frozen.
    pub(super) fn from_mesh(mesh: &Mesh<3>) -> Result<Self, MeshError> {
        let mut nodes = Vec::with_capacity(mesh.number_of_elements());
        let mut blocks = Vec::with_capacity(mesh.number_of_elements());
        let mut labels = Vec::with_capacity(mesh.number_of_elements());
        let mut labeled = Vec::with_capacity(mesh.number_of_element_blocks());
        for (index, block) in mesh.iter().enumerate() {
            let Connectivity::Tetrahedral(tetrahedra) = block else {
                return Err(MeshError::TetrahedraRequired);
            };
            let given = block.element_labels();
            labeled.push(given.is_some());
            for (element, corners) in tetrahedra.iter().enumerate() {
                nodes.push(*corners);
                blocks.push(index);
                labels.push(given.map_or(0, |given| given[element]));
            }
        }
        let mut tetrahedra = Self::new(nodes)?;
        tetrahedra.next_label = labels.iter().max().map_or(0, |largest| largest + 1);
        tetrahedra.blocks = blocks;
        tetrahedra.labels = labels;
        tetrahedra.labeled = labeled;
        tetrahedra.repairable = tetrahedra.can_repair(mesh.coordinates());
        for set in mesh.side_sets() {
            for &(element, _) in set.sides() {
                if let Some(frozen) = tetrahedra.frozen.get_mut(element) {
                    *frozen = true;
                }
            }
        }
        Ok(tetrahedra)
    }
    /// The tetrahedra with these nodes, which must meet face to face.
    pub(super) fn new(nodes: Vec<[usize; 4]>) -> Result<Self, MeshError> {
        let mut neighbors = vec![[NONE; 4]; nodes.len()];
        let mut open = FxHashMap::<[usize; 3], Option<(usize, usize)>>::default();
        for (tetrahedron, corners) in nodes.iter().enumerate() {
            for slot in 0..4 {
                match open.entry(face(corners, slot)) {
                    Entry::Vacant(entry) => {
                        entry.insert(Some((tetrahedron, slot)));
                    }
                    Entry::Occupied(mut entry) => {
                        let Some((other, other_slot)) = entry.insert(None) else {
                            return Err(MeshError::Nonconforming);
                        };
                        neighbors[tetrahedron][slot] = other;
                        neighbors[other][other_slot] = tetrahedron;
                    }
                }
            }
        }
        Ok(Self {
            faces: open.into_keys().collect(),
            repairable: false,
            blocks: vec![0; nodes.len()],
            labels: vec![0; nodes.len()],
            labeled: vec![false],
            next_label: 0,
            frozen: vec![false; nodes.len()],
            nodes,
            neighbors,
            free: Vec::new(),
        })
    }
    /// The number of tetrahedra.
    pub(super) fn len(&self) -> usize {
        self.nodes.len() - self.free.len()
    }
    /// The slots of the tetrahedra, in increasing order.
    pub(super) fn slots(&self) -> impl Iterator<Item = usize> {
        (0..self.nodes.len()).filter(|&slot| self.is_alive(slot))
    }
    pub(super) fn is_alive(&self, slot: usize) -> bool {
        self.nodes[slot][0] != DEAD
    }
    /// The nodes of a tetrahedron.
    pub(super) fn nodes(&self, slot: usize) -> [usize; 4] {
        debug_assert!(self.is_alive(slot));
        self.nodes[slot]
    }
    /// The tetrahedron across the face opposite a node of a tetrahedron, if there is one.
    pub(super) fn neighbor(&self, slot: usize, opposite: usize) -> Option<usize> {
        debug_assert!(self.is_alive(slot));
        Some(self.neighbors[slot][opposite]).filter(|&neighbor| neighbor != NONE)
    }
    /// The block of a tetrahedron.
    pub(super) fn block(&self, slot: usize) -> usize {
        self.blocks[slot]
    }
    /// Whether a tetrahedron is to be left as it is.
    pub(super) fn is_frozen(&self, slot: usize) -> bool {
        self.frozen[slot]
    }
    /// The nodes of every tetrahedron, in the order of their slots.
    #[cfg(test)]
    pub(super) fn to_nodes(&self) -> Vec<[usize; 4]> {
        self.slots().map(|slot| self.nodes[slot]).collect()
    }
    /// The tetrahedra around the edge between two nodes, each sharing a face with the next, from
    /// one that has the edge, if they close up and there are no more than `limit` of them. There
    /// are none where the edge is on the boundary or the ring is longer.
    pub(super) fn ring(&self, start: usize, edge: [usize; 2], limit: usize) -> Option<Vec<usize>> {
        let mut ring = vec![start];
        let mut current = start;
        let (mut behind, _) = self.others(start, edge)?;
        loop {
            let (first, second) = self.others(current, edge)?;
            let ahead = if first == behind { second } else { first };
            let position = self.nodes[current]
                .iter()
                .position(|&node| node == behind)?;
            let next = self.neighbor(current, position)?;
            if next == start {
                return Some(ring);
            }
            if ring.len() == limit {
                return None;
            }
            ring.push(next);
            current = next;
            behind = ahead;
        }
    }
    /// The two nodes of a tetrahedron that are not on an edge of it.
    fn others(&self, slot: usize, edge: [usize; 2]) -> Option<(usize, usize)> {
        let mut others = self.nodes[slot]
            .into_iter()
            .filter(|node| !edge.contains(node));
        Some((others.next()?, others.next()?))
    }
    /// The nodes around an edge, in the order of the tetrahedra of its ring, where the nodes
    /// from one of them to the next are those of the tetrahedron between them.
    pub(super) fn ring_nodes(&self, ring: &[usize], edge: [usize; 2]) -> Option<Vec<usize>> {
        let mut behind = self.others(*ring.first()?, edge)?.0;
        let mut nodes = Vec::with_capacity(ring.len());
        for &slot in ring {
            nodes.push(behind);
            let (first, second) = self.others(slot, edge)?;
            behind = if first == behind { second } else { first };
        }
        Some(nodes)
    }
    /// Takes out a tetrahedron, leaving the faces that it shared on the boundary.
    pub(super) fn remove(&mut self, slot: usize) {
        for opposite in 0..4 {
            if self.neighbor(slot, opposite).is_none() {
                self.faces.remove(&face(&self.nodes[slot], opposite));
            }
            if let Some(across) = self.neighbor(slot, opposite) {
                self.neighbors[across]
                    .iter_mut()
                    .filter(|back| **back == slot)
                    .for_each(|back| *back = NONE);
            }
        }
        self.nodes[slot] = [DEAD; 4];
        self.neighbors[slot] = [NONE; 4];
        self.free.push(slot);
    }
}

/// The three nodes of the face opposite a node, in increasing order.
pub(super) fn face(nodes: &[usize; 4], opposite: usize) -> [usize; 3] {
    let mut face = [0; 3];
    let mut count = 0;
    for (slot, &node) in nodes.iter().enumerate() {
        if slot != opposite {
            face[count] = node;
            count += 1;
        }
    }
    face.sort_unstable();
    face
}
