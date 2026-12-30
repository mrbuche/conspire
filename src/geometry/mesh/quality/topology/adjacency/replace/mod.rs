#[cfg(test)]
mod test;

use super::{DEAD, NONE, Tetrahedra, face};
use crate::{
    geometry::mesh::MeshError,
    hash::{FxHashMap, FxHashSet},
};

impl Tetrahedra {
    /// Takes out the tetrahedra in `old`, which must be connected, and puts in `new` in their
    /// place, and returns the slots of those put in.
    ///
    /// The faces of `new` that are not shared by two of them must be the faces of `old` that are
    /// not shared by two of them, no more and no fewer, and those that are shared must not be
    /// faces of a tetrahedron that stays, which can be so only where the mesh is tangled. Where
    /// either is not so, nothing is changed.
    pub(in super::super) fn replace(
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
