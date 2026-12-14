#[cfg(test)]
mod test;

use crate::{
    geometry::mesh::{Connectivity, Mesh, MeshError},
    hash::FxHashMap,
};
use std::collections::hash_map::Entry;

/// What a face has on its other side when it is on the boundary.
pub(super) const NONE: usize = usize::MAX;

const DEAD: usize = usize::MAX - 1;

/// Tetrahedra that can be taken out and put back, each knowing the tetrahedron across each face.
///
/// A tetrahedron stays in its place, its slot, for as long as it is there, and a slot that is
/// freed is used again by the next tetrahedron put in.
pub(super) struct Tetrahedra {
    nodes: Vec<[usize; 4]>,
    neighbors: Vec<[usize; 4]>,
    free: Vec<usize>,
}

impl Tetrahedra {
    /// The tetrahedra of a mesh, which must meet face to face.
    pub(super) fn from_mesh(mesh: &Mesh<3>) -> Result<Self, MeshError> {
        let mut nodes = Vec::with_capacity(mesh.number_of_elements());
        for block in mesh.iter() {
            let Connectivity::Tetrahedral(block) = block else {
                return Err(MeshError::TetrahedraRequired);
            };
            nodes.extend(block.iter().copied());
        }
        Self::new(nodes)
    }
    /// The tetrahedra with these nodes, which must meet face to face.
    pub(super) fn new(nodes: Vec<[usize; 4]>) -> Result<Self, MeshError> {
        let mut neighbors = vec![[NONE; 4]; nodes.len()];
        let mut open: FxHashMap<[usize; 3], Option<(usize, usize)>> = FxHashMap::default();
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
    /// The nodes of every tetrahedron, in the order of their slots.
    pub(super) fn to_nodes(&self) -> Vec<[usize; 4]> {
        self.slots().map(|slot| self.nodes[slot]).collect()
    }
    /// Takes out the tetrahedra in `old`, which must be connected, and puts in `new` in their
    /// place, and returns the slots of those put in.
    ///
    /// The faces of `new` that are not shared by two of them must be the faces of `old` that are
    /// not shared by two of them, no more and no fewer. Where they are not, nothing is changed.
    pub(super) fn replace(
        &mut self,
        old: &[usize],
        new: &[[usize; 4]],
    ) -> Result<Vec<usize>, MeshError> {
        let mut outer = FxHashMap::<[usize; 3], usize>::default();
        for &slot in old {
            if slot >= self.nodes.len() || !self.is_alive(slot) {
                return Err(MeshError::Nonconforming);
            }
            for opposite in 0..4 {
                let across = self.neighbors[slot][opposite];
                if across == NONE || !old.contains(&across) {
                    outer.insert(face(&self.nodes[slot], opposite), across);
                }
            }
        }
        let mut inner = FxHashMap::<[usize; 3], Vec<(usize, usize)>>::default();
        for (index, corners) in new.iter().enumerate() {
            for opposite in 0..4 {
                inner
                    .entry(face(corners, opposite))
                    .or_default()
                    .push((index, opposite));
            }
        }
        let mut used = 0;
        for (key, sides) in &inner {
            let is_outer = outer.contains_key(key);
            used += usize::from(is_outer);
            if sides.len() != if is_outer { 1 } else { 2 } {
                return Err(MeshError::Nonconforming);
            }
        }
        if used != outer.len() {
            return Err(MeshError::Nonconforming);
        }
        for &slot in old {
            self.nodes[slot] = [DEAD; 4];
            self.neighbors[slot] = [NONE; 4];
            self.free.push(slot);
        }
        let slots: Vec<usize> = new
            .iter()
            .map(|&corners| match self.free.pop() {
                Some(slot) => {
                    self.nodes[slot] = corners;
                    slot
                }
                None => {
                    self.nodes.push(corners);
                    self.neighbors.push([NONE; 4]);
                    self.nodes.len() - 1
                }
            })
            .collect();
        for (key, sides) in &inner {
            let first = sides[0];
            match outer.get(key) {
                Some(&across) => {
                    self.neighbors[slots[first.0]][first.1] = across;
                    if across != NONE {
                        let back = (0..4)
                            .find(|&opposite| face(&self.nodes[across], opposite) == *key)
                            .expect("a neighbor shares the face it is the neighbor across");
                        self.neighbors[across][back] = slots[first.0];
                    }
                }
                None => {
                    let second = sides[1];
                    self.neighbors[slots[first.0]][first.1] = slots[second.0];
                    self.neighbors[slots[second.0]][second.1] = slots[first.0];
                }
            }
        }
        Ok(slots)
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
