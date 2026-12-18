#[cfg(test)]
mod test;

use super::{
    super::Predicates,
    Delaunay,
    shells::{FACES, Shell},
};
use crate::hash::FxHashSet;
use core::cmp::Ordering;

/// A triangle with the node that is smallest first, turned the same way.
fn rotated([a, b, c]: [usize; 3]) -> [usize; 3] {
    if a < b && a < c {
        [a, b, c]
    } else if b < c {
        [b, c, a]
    } else {
        [c, a, b]
    }
}

/// How far apart, as a part of their size, two boxes around rounded coordinates have to be for the
/// exact points within them to be apart.
const ROUNDING: f64 = 1e-12;

/// Whether orientations are not some to one side and some to the other.
fn agree(orientations: [Ordering; 3]) -> bool {
    !(orientations.contains(&Ordering::Less) && orientations.contains(&Ordering::Greater))
}

impl Delaunay<3> {
    fn turn(&self, nodes: [usize; 4]) -> Ordering {
        self.orient_nodes(|slot| (nodes[slot], &self.points[nodes[slot]]))
    }
    /// Tetrahedra that fill a shell, each with its first three nodes turned toward the fourth,
    /// or none if it cannot be filled with tetrahedra between its nodes.
    ///
    /// The triangles of the shell are the first that are without a tetrahedron. One of them at a
    /// time is given the node that makes a tetrahedron with no other node in its sphere, among
    /// those whose tetrahedron cuts no triangle, with ties broken as everywhere, and the other
    /// faces of the tetrahedron are then without one, unless they were already.
    pub(super) fn wrap(&self, shell: &Shell) -> Option<Vec<[usize; 4]>> {
        let mut open: FxHashSet<[usize; 3]> =
            shell.faces.iter().map(|&face| rotated(face)).collect();
        let mut waiting: Vec<[usize; 3]> = shell.faces.iter().map(|&face| rotated(face)).collect();
        let mut elements = Vec::new();
        while let Some(face) = waiting.pop() {
            if !open.contains(&face) {
                continue;
            }
            let apex = self.apex(face, shell, &open)?;
            let element = [face[0], face[1], face[2], apex];
            elements.push(element);
            FACES.iter().for_each(|slots| {
                let inward = slots.map(|slot| element[slot]);
                if !open.remove(&rotated(inward)) {
                    let [a, b, c] = inward;
                    let outward = rotated([a, c, b]);
                    open.insert(outward);
                    waiting.push(outward)
                }
            })
        }
        Some(elements)
    }
    /// The node that finishes a face.
    fn apex(
        &self,
        [a, b, c]: [usize; 3],
        shell: &Shell,
        open: &FxHashSet<[usize; 3]>,
    ) -> Option<usize> {
        let mut candidates: Vec<usize> = shell
            .nodes
            .iter()
            .copied()
            .filter(|&node| self.turn([a, b, c, node]) == Ordering::Greater)
            .collect();
        loop {
            let best = candidates.iter().copied().reduce(|best, node| {
                let nodes = [a, b, c, best, node];
                if self.ball_nodes(|slot| (nodes[slot], &self.points[nodes[slot]]))
                    == Ordering::Greater
                {
                    node
                } else {
                    best
                }
            })?;
            let element = [a, b, c, best];
            if shell
                .faces
                .iter()
                .chain(open)
                .all(|&triangle| !self.cuts(element, triangle))
            {
                return Some(best);
            }
            candidates.retain(|&node| node != best);
        }
    }
    /// Whether a triangle meets a tetrahedron other than in the corners, edge or face they share.
    pub(super) fn cuts(&self, element: [usize; 4], triangle: [usize; 3]) -> bool {
        if self.apart(element, triangle) {
            return false;
        }
        let [u, v, w] = triangle;
        let faces = FACES.map(|slots| slots.map(|slot| element[slot]));
        let inside = |node: usize| {
            !element.contains(&node)
                && faces
                    .iter()
                    .all(|&[a, b, c]| self.turn([a, b, c, node]) != Ordering::Less)
        };
        let [a, b, c, d] = element;
        triangle.into_iter().any(inside)
            || [[u, v], [v, w], [w, u]]
                .into_iter()
                .any(|edge| faces.into_iter().any(|face| self.meets(edge, face)))
            || [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]]
                .into_iter()
                .any(|edge| self.meets(edge, triangle))
    }
    /// Whether some coordinate of every corner of one is beyond that of every corner of the other,
    /// by more than rounding could account for.
    fn apart(&self, element: [usize; 4], triangle: [usize; 3]) -> bool {
        let range = |nodes: &[usize], axis: usize| {
            nodes
                .iter()
                .map(|&node| self.points[node][axis].value())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                    (low.min(value), high.max(value))
                })
        };
        let reach = |nodes: &[usize], axis: usize| {
            nodes
                .iter()
                .flat_map(|&node| {
                    let ends = self
                        .splits
                        .get(node)
                        .copied()
                        .flatten()
                        .map(|split| split.ends);
                    [
                        Some(node),
                        ends.map(|ends| ends[0]),
                        ends.map(|ends| ends[1]),
                    ]
                })
                .flatten()
                .map(|node| self.points[node][axis].value().abs())
                .fold(0.0, f64::max)
        };
        (0..3).any(|axis| {
            let ((low, high), (from, to)) = (range(&element, axis), range(&triangle, axis));
            let margin = ROUNDING * reach(&element, axis).max(reach(&triangle, axis));
            high + margin < from || to + margin < low
        })
    }
    /// Whether a segment that is not in the plane of a triangle meets it other than in a node of
    /// theirs.
    ///
    /// A segment in the plane is passed over. Where one of an edge or a face of a tetrahedron
    /// meets a triangle within their plane, a face or an edge that is out of it meets it too.
    fn meets(&self, [p, q]: [usize; 2], triangle: [usize; 3]) -> bool {
        let [a, b, c] = triangle;
        let [from, to] = [p, q].map(|node| self.turn([a, b, c, node]));
        from != to
            && !(from == Ordering::Equal && triangle.contains(&p))
            && !(to == Ordering::Equal && triangle.contains(&q))
            && agree([[a, b], [b, c], [c, a]].map(|[r, s]| self.turn([p, q, r, s])))
    }
}
