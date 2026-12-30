#[cfg(test)]
mod test;

mod rebuild;

use crate::{
    geometry::{
        Coordinates,
        mesh::{Connectivity, Mesh, MeshError},
    },
    hash::{FxHashMap, FxHashSet},
    math::{CrossProduct, Quantity},
    units::Volume,
};
use core::array::from_fn;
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
    /// Whether every two tetrahedra that share a face number their nodes so that it is turned
    /// opposite ways from them, and the volume of them all, in that numbering, is positive.
    ///
    /// Then a tetrahedron that is not positive is inverted or flat, and not numbered the other way.
    fn can_repair(&self, points: &Coordinates<3>) -> bool {
        let mut volume = Quantity::<Volume>::default();
        let agreed = self.slots().all(|slot| {
            let [a, b, c, d] = self.nodes[slot].map(|node| &points[node]);
            volume += (b - a).cross(c - a) * (d - a);
            (0..4).all(|opposite| {
                self.neighbor(slot, opposite).is_none_or(|across| {
                    let key = face(&self.nodes[slot], opposite);
                    (0..4)
                        .find(|&back| face(&self.nodes[across], back) == key)
                        .is_some_and(|back| {
                            turned(&self.nodes[slot], opposite) != turned(&self.nodes[across], back)
                        })
                })
            })
        });
        agreed && volume > Quantity::default()
    }
    /// Whether tetrahedra that are inverted or flat can be taken out.
    pub(super) fn is_repairable(&self) -> bool {
        self.repairable
    }
    /// Whether `new` can be put in place of `old` with every face numbered as it must be: the
    /// faces around them turned as they were, and those between two of `new` opposite ways.
    pub(super) fn fits(&self, old: &[usize], new: &[[usize; 4]]) -> bool {
        let mut around = FxHashMap::default();
        for &slot in old {
            for opposite in 0..4 {
                if self
                    .neighbor(slot, opposite)
                    .is_none_or(|across| !old.contains(&across))
                {
                    let nodes = &self.nodes[slot];
                    around.insert(face(nodes, opposite), turned(nodes, opposite));
                }
            }
        }
        let mut within = FxHashMap::default();
        new.iter().all(|nodes| {
            (0..4).all(|opposite| {
                let key = face(nodes, opposite);
                let way = turned(nodes, opposite);
                match around.get(&key) {
                    Some(&before) => way == before,
                    None => within.insert(key, way).is_none_or(|other| way != other),
                }
            })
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
    /// Takes out the tetrahedra in `old`, which must be connected, and puts in `new` in their
    /// place, and returns the slots of those put in.
    ///
    /// The faces of `new` that are not shared by two of them must be the faces of `old` that are
    /// not shared by two of them, no more and no fewer, and those that are shared must not be
    /// faces of a tetrahedron that stays, which can be so only where the mesh is tangled. Where
    /// either is not so, nothing is changed.
    pub(super) fn replace(
        &mut self,
        old: &[usize],
        new: &[[usize; 4]],
    ) -> Result<Vec<usize>, MeshError> {
        if old.is_empty() {
            return Err(MeshError::Nonconforming);
        }
        let mut outer = FxHashMap::default();
        let mut taken = FxHashSet::default();
        for &slot in old {
            if slot >= self.nodes.len() || !self.is_alive(slot) {
                return Err(MeshError::Nonconforming);
            }
            for opposite in 0..4 {
                let across = self.neighbors[slot][opposite];
                if across == NONE || !old.contains(&across) {
                    outer.insert(face(&self.nodes[slot], opposite), across);
                } else {
                    taken.insert(face(&self.nodes[slot], opposite));
                }
            }
        }
        let mut inner = FxHashMap::<_, Vec<_>>::default();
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
            if sides.len() != if is_outer { 1 } else { 2 }
                || (!is_outer && self.faces.contains(key) && !taken.contains(key))
            {
                return Err(MeshError::Nonconforming);
            }
        }
        if used != outer.len() {
            return Err(MeshError::Nonconforming);
        }
        taken.iter().for_each(|key| {
            self.faces.remove(key);
        });
        self.faces.extend(inner.keys());
        let block = self.blocks[old[0]];
        let reused: Vec<usize> = old.iter().map(|&slot| self.labels[slot]).collect();
        for &slot in old {
            self.nodes[slot] = [DEAD; 4];
            self.neighbors[slot] = [NONE; 4];
            self.free.push(slot);
        }
        let slots: Vec<usize> = new
            .iter()
            .enumerate()
            .map(|(index, &corners)| {
                let label = match reused.get(index) {
                    Some(&label) => label,
                    None if self.labeled[block] => {
                        self.next_label += 1;
                        self.next_label - 1
                    }
                    None => 0,
                };
                match self.free.pop() {
                    Some(slot) => {
                        self.nodes[slot] = corners;
                        self.blocks[slot] = block;
                        self.labels[slot] = label;
                        self.frozen[slot] = false;
                        slot
                    }
                    None => {
                        self.nodes.push(corners);
                        self.neighbors.push([NONE; 4]);
                        self.blocks.push(block);
                        self.labels.push(label);
                        self.frozen.push(false);
                        self.nodes.len() - 1
                    }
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

/// Which way round the face opposite a node is turned as seen from the tetrahedron, which is
/// found from the order of its nodes and not from where they are.
fn turned(nodes: &[usize; 4], opposite: usize) -> bool {
    let [a, b, c] = from_fn(|slot| nodes[slot + usize::from(slot >= opposite)]);
    let swaps = usize::from(a > b) + usize::from(a > c) + usize::from(b > c);
    !(swaps + opposite).is_multiple_of(2)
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
