#[cfg(test)]
mod test;

use super::{super::Predicates, Delaunay, crossed::Crossed};
use crate::hash::{FxHashMap, FxHashSet};
use core::cmp::Ordering;

/// What bounds the space on one side of a facet where its tetrahedra are to be taken out.
pub(super) struct Shell {
    /// The triangles, each turned so that a point within it is on the positive side of them, as
    /// the fourth node of a tetrahedron is of its first three.
    pub(super) faces: Vec<[usize; 3]>,
    /// The nodes that tetrahedra within it can have, in increasing order.
    pub(super) nodes: Vec<usize>,
}

impl Shell {
    /// Whether every edge is in as many faces turned one way as the other, so that nothing can be
    /// filled in against it where it is not closed.
    pub(super) fn is_closed(&self) -> bool {
        let mut balance = FxHashMap::<[usize; 2], i32>::default();
        self.faces.iter().for_each(|&[a, b, c]| {
            [[a, b], [b, c], [c, a]].iter().for_each(|&[u, v]| {
                *balance.entry([u.min(v), u.max(v)]).or_default() += if u < v { 1 } else { -1 }
            })
        });
        balance.values().all(|&balance| balance == 0)
    }
}

/// The nodes of the face opposite each slot of a tetrahedron, turned toward the node in the slot.
pub(super) const FACES: [[usize; 3]; 4] = [[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]];

fn reversed([a, b, c]: [usize; 3]) -> [usize; 3] {
    [a, c, b]
}

impl Delaunay<3> {
    /// The shells above and below the triangles of a part that is crossed, where above is the
    /// positive side of the first of them.
    ///
    /// Each is made of the faces of the tetrahedra to be taken out that others share, on its side,
    /// and of the triangles of the part. A face between two of them that is a wall, being a
    /// triangle of another facet, is in its shell twice, turned both ways, so that tetrahedra are
    /// made against each side of it.
    pub(super) fn shells(&self, part: &Crossed, walls: &FxHashSet<[usize; 3]>) -> [Shell; 2] {
        let orientation =
            |nodes: [usize; 4]| self.orient_nodes(|slot| (nodes[slot], &self.points[nodes[slot]]));
        let [a, b, c] = part.triangles[0];
        let taken: FxHashSet<usize> = part.elements.iter().copied().collect();
        let mut sides = FxHashMap::<usize, Ordering>::default();
        part.elements.iter().for_each(|&element| {
            self.nodes(element).iter().for_each(|&node| {
                sides
                    .entry(node)
                    .or_insert_with(|| orientation([a, b, c, node]));
            })
        });
        let shell_of = |face: [usize; 3]| {
            face.iter()
                .map(|node| sides[node])
                .find(|&side| side != Ordering::Equal)
                .map(|side| usize::from(side == Ordering::Less))
                .expect("a face of a crossed tetrahedron is not in the plane of the facet")
        };
        let mut faces = [Vec::new(), Vec::new()];
        part.elements.iter().for_each(|&element| {
            (0..4).for_each(|slot| {
                let neighbor = self.neighbors(element)[slot];
                let face = FACES[slot].map(|other| self.nodes(element)[other]);
                if !taken.contains(&neighbor) {
                    faces[shell_of(face)].push(face)
                } else if element < neighbor {
                    let mut nodes = face;
                    nodes.sort_unstable();
                    if walls.contains(&nodes) {
                        faces[shell_of(face)].extend([face, reversed(face)])
                    }
                }
            })
        });
        let &above = sides
            .iter()
            .filter(|&(_, &side)| side == Ordering::Greater)
            .map(|(node, _)| node)
            .min()
            .expect("a crossed tetrahedron has a node above");
        part.triangles.iter().for_each(|&[a, b, c]| {
            let up = if orientation([a, b, c, above]) == Ordering::Greater {
                [a, b, c]
            } else {
                [a, c, b]
            };
            faces[0].push(up);
            faces[1].push(reversed(up));
        });
        let [upper, lower] = faces;
        [(upper, Ordering::Less), (lower, Ordering::Greater)].map(|(faces, other)| {
            let mut nodes = sides
                .iter()
                .filter(|&(_, &side)| side != other && side != Ordering::Equal)
                .map(|(&node, _)| node)
                .chain(faces.iter().flatten().copied())
                .collect::<Vec<_>>();
            nodes.sort_unstable();
            nodes.dedup();
            Shell { faces, nodes }
        })
    }
}
