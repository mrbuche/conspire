#[cfg(test)]
mod test;

use super::{Tetrahedra, face};
use crate::{
    geometry::Coordinates,
    hash::FxHashMap,
    math::{CrossProduct, Quantity},
    units::Volume,
};
use core::array::from_fn;

impl Tetrahedra {
    /// Whether every two tetrahedra that share a face number their nodes so that it is turned
    /// opposite ways from them, and the volume of them all, in that numbering, is positive.
    ///
    /// Then a tetrahedron that is not positive is inverted or flat, and not numbered the other way.
    pub(super) fn can_repair(&self, points: &Coordinates<3>) -> bool {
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
    pub(in super::super) fn is_repairable(&self) -> bool {
        self.repairable
    }
    /// Whether `new` can be put in place of `old` with every face numbered as it must be: the
    /// faces around them turned as they were, and those between two of `new` opposite ways.
    pub(in super::super) fn fits(&self, old: &[usize], new: &[[usize; 4]]) -> bool {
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
}

/// Which way round the face opposite a node is turned as seen from the tetrahedron, which is
/// found from the order of its nodes and not from where they are.
fn turned(nodes: &[usize; 4], opposite: usize) -> bool {
    let [a, b, c] = from_fn(|slot| nodes[slot + usize::from(slot >= opposite)]);
    let swaps = usize::from(a > b) + usize::from(a > c) + usize::from(b > c);
    !(swaps + opposite).is_multiple_of(2)
}
