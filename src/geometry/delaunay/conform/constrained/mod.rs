#[cfg(test)]
mod test;

use super::super::{Delaunay, face, insert::Cavity};
use crate::{geometry::Coordinate, hash::FxHashSet};

impl Delaunay<3> {
    /// The tetrahedra that adding a point would replace, kept to the space that the tetrahedron
    /// `seed` is in, where walls are not crossed, so that the walls stay faces.
    ///
    /// The point is to be the node `node`, which is the number of nodes. It starts with the
    /// tetrahedra reached from the seed without crossing a wall whose spheres hold the point, as
    /// for any node.[^1] The triangulation is not Delaunay across walls, so these are not
    /// enough for the tetrahedra joining the point to the faces around them to fit together. Any
    /// tetrahedron with a face around them that the point does not see from inside, strictly and
    /// exactly, is taken out of them, until none is, and the replacements are all positive.
    ///
    /// It is none if a wall is between the seed and the point, if the seed is itself taken out
    /// because a face of it is not seen from inside by the point, if a wall would be inside what
    /// is replaced, or if a node would be left with no tetrahedron, which cannot happen where the
    /// triangulation is Delaunay but can where it is not.
    ///
    /// [^1]: A. Bowyer, [Comput. J. **24**, 162 (1981)](https://doi.org/10.1093/comjnl/24.2.162).
    pub(super) fn cavity_within(
        &self,
        seed: usize,
        node: usize,
        point: &Coordinate<3>,
        walls: &FxHashSet<[usize; 3]>,
    ) -> Option<Cavity> {
        let wall = |simplex: usize, slot: usize| walls.contains(&face(self.nodes(simplex), slot));
        if self.infinite(seed).is_some() || !self.conflicts(seed, node, point) {
            return None;
        }
        let mut inside = FxHashSet::default();
        inside.insert(seed);
        let mut waiting = vec![seed];
        let mut apart = FxHashSet::default();
        while let Some(simplex) = waiting.pop() {
            for slot in 0..4 {
                let neighbor = self.neighbors(simplex)[slot];
                if wall(simplex, slot)
                    || inside.contains(&neighbor)
                    || apart.contains(&neighbor)
                    || self.infinite(neighbor).is_some()
                {
                    continue;
                }
                if self.conflicts(neighbor, node, point) {
                    inside.insert(neighbor);
                    waiting.push(neighbor);
                } else {
                    apart.insert(neighbor);
                }
            }
        }
        let unseen = |simplex, slot| {
            let nodes = self.nodes(simplex);
            let turn = self.orientation(simplex, 0, nodes[0], &self.points[nodes[0]]);
            self.orientation(simplex, slot, node, point) != turn
        };
        let mut taken = Vec::new();
        for &simplex in &inside {
            for slot in 0..4 {
                if inside.contains(&self.neighbors(simplex)[slot]) {
                    if wall(simplex, slot) {
                        return None;
                    }
                } else if unseen(simplex, slot) {
                    taken.push(simplex);
                    break;
                }
            }
        }
        while let Some(simplex) = taken.pop() {
            if !inside.remove(&simplex) {
                continue;
            }
            if simplex == seed {
                return None;
            }
            for &neighbor in self.neighbors(simplex) {
                if inside.contains(&neighbor) {
                    let back = self
                        .neighbors(neighbor)
                        .iter()
                        .position(|&other| other == simplex)
                        .expect("the neighbor does not point back");
                    if unseen(neighbor, back) {
                        taken.push(neighbor);
                    }
                }
            }
        }
        let mut simplices: Vec<usize> = inside.iter().copied().collect();
        simplices.sort_unstable();
        let boundary = simplices
            .iter()
            .flat_map(|&simplex| {
                let inside = &inside;
                (0..4).filter_map(move |slot| {
                    let neighbor = self.neighbors(simplex)[slot];
                    (!inside.contains(&neighbor)).then(|| {
                        let mut nodes = [0; 4];
                        nodes.copy_from_slice(self.nodes(simplex));
                        nodes[slot] = node;
                        let back = self
                            .neighbors(neighbor)
                            .iter()
                            .position(|&other| other == simplex)
                            .expect("the neighbor does not point back");
                        (nodes, slot, neighbor, back)
                    })
                })
            })
            .collect();
        let boundary: Vec<_> = boundary;
        let on_boundary: FxHashSet<usize> = boundary
            .iter()
            .flat_map(|&(nodes, slot, _, _)| {
                (0..4)
                    .filter(move |&other| other != slot)
                    .map(move |other| nodes[other])
            })
            .collect();
        if simplices.iter().any(|&simplex| {
            self.nodes(simplex)
                .iter()
                .any(|other| !on_boundary.contains(other))
        }) {
            return None;
        }
        Some(Cavity {
            simplices,
            boundary,
        })
    }
}
