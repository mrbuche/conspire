#[cfg(test)]
mod test;

use super::{
    super::{Predicates, Split},
    Delaunay, Facet,
};
use crate::{hash::FxHashMap, math::Tensor};
use core::{cmp::Ordering, iter::once};

/// The points that split segments and facets, by what they were placed on.
#[derive(Default)]
pub(super) struct Splits {
    /// By segment, in order from its first node to its second.
    pub(super) segments: FxHashMap<[usize; 2], Vec<usize>>,
    /// By the triangle of the surface they were placed in, with its nodes in increasing order.
    pub(super) triangles: FxHashMap<[usize; 3], Vec<usize>>,
}

impl Splits {
    /// The points that split a segment, in order from its first node to its second.
    pub(super) fn get(&self, segment: &[usize; 2]) -> Option<&Vec<usize>> {
        self.segments.get(segment)
    }
    /// The points placed in a triangle of the surface.
    pub(super) fn within(&self, mut triangle: [usize; 3]) -> &[usize] {
        triangle.sort_unstable();
        self.triangles.get(&triangle).map_or(&[], Vec::as_slice)
    }
}

/// The directed edges of a triangle.
fn sides([a, b, c]: [usize; 3]) -> [[usize; 2]; 3] {
    [[a, b], [b, c], [c, a]]
}

/// Triangles that are found by their directed edges.
#[derive(Default)]
struct Triangles {
    nodes: Vec<[usize; 3]>,
    owners: FxHashMap<[usize; 2], usize>,
}

impl Triangles {
    fn set(&mut self, index: usize, triangle: [usize; 3]) {
        if index == self.nodes.len() {
            self.nodes.push(triangle)
        } else {
            sides(self.nodes[index]).iter().for_each(|side| {
                if self.owners.get(side) == Some(&index) {
                    self.owners.remove(side);
                }
            });
            self.nodes[index] = triangle
        }
        sides(triangle).into_iter().for_each(|side| {
            self.owners.insert(side, index);
        })
    }
    /// The node of a triangle that is not an end of one of its edges.
    fn apex(&self, index: usize, [u, v]: [usize; 2]) -> usize {
        self.nodes[index]
            .into_iter()
            .find(|&node| node != u && node != v)
            .expect("a triangle has three nodes")
    }
    /// Replaces the triangle with an edge of the outline by ones that join its apex to the parts
    /// of the edge between the points, which are in order along it.
    fn split(&mut self, [u, v]: [usize; 2], points: impl Iterator<Item = usize>) {
        let mut index = self.owners[&[u, v]];
        let apex = self.apex(index, [u, v]);
        let mut from = u;
        points.chain([v]).for_each(|to| {
            self.set(index, [from, to, apex]);
            from = to;
            index = self.nodes.len();
        })
    }
    /// Replaces a triangle with three that join a point inside it to its edges.
    fn divide(&mut self, index: usize, node: usize) {
        let [a, b, c] = self.nodes[index];
        self.set(index, [a, b, node]);
        self.set(self.nodes.len(), [b, c, node]);
        self.set(self.nodes.len(), [c, a, node]);
    }
}

impl Delaunay<3> {
    /// The points that split segments and facets, by what they were placed on.
    pub(super) fn grouped_splits(&self) -> Splits {
        let mut segments = FxHashMap::<[usize; 2], Vec<(f64, usize)>>::default();
        let mut splits = Splits::default();
        self.splits
            .iter()
            .take(self.points.len())
            .enumerate()
            .for_each(|(node, split)| match *split {
                Some(Split::Segment { ends, fraction }) => {
                    segments.entry(ends).or_default().push((fraction, node))
                }
                Some(Split::Facet { mut corners, .. }) => {
                    corners.sort_unstable();
                    splits.triangles.entry(corners).or_default().push(node)
                }
                None => {}
            });
        splits.segments = segments
            .into_iter()
            .map(|(segment, mut points)| {
                points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                (segment, points.into_iter().map(|(_, node)| node).collect())
            })
            .collect();
        splits
    }
    /// The constrained Delaunay triangulation of a facet with the points that split its segments
    /// and those placed in it, each triangle turning as those of the surface do.
    ///
    /// It starts from the triangles of the surface, splits those with a segment that has points
    /// on it, adds the points placed in the facet to the triangles that hold them, and flips edges
    /// between two triangles until none has a node of one inside the circle of the other. The
    /// circle is where the plane of the facet cuts the sphere through the triangle and a node off
    /// the plane, so that the tests are those of the tetrahedra, exact and with the same ties
    /// broken the same way.
    pub(super) fn facet_triangles(&self, facet: &Facet, splits: &Splits) -> Vec<[usize; 3]> {
        let mut triangles = Triangles::default();
        facet
            .triangles
            .iter()
            .enumerate()
            .for_each(|(index, &triangle)| triangles.set(index, triangle));
        let outline: Vec<[usize; 2]> = facet
            .triangles
            .iter()
            .flat_map(|&triangle| sides(triangle))
            .filter(|&[u, v]| !triangles.owners.contains_key(&[v, u]))
            .collect();
        outline.into_iter().for_each(|[u, v]| {
            if let Some(points) = splits.get(&[u.min(v), u.max(v)]) {
                if u < v {
                    triangles.split([u, v], points.iter().copied())
                } else {
                    triangles.split([u, v], points.iter().rev().copied())
                }
            }
        });
        let point = |node: usize| (node, &self.points[node]);
        let first = facet.triangles[0];
        let (off, turn) = (0..self.points.len())
            .map(|node| {
                let turn =
                    self.orient_nodes(|slot| point(if slot == 3 { node } else { first[slot] }));
                (node, turn)
            })
            .find(|&(_, turn)| turn != Ordering::Equal)
            .expect("the points are not in one plane");
        facet
            .triangles
            .iter()
            .flat_map(|&triangle| splits.within(triangle))
            .for_each(|&node| self.add_within(&mut triangles, node, off, turn));
        let mut edges: Vec<[usize; 2]> = triangles
            .nodes
            .iter()
            .flat_map(|&triangle| sides(triangle))
            .collect();
        while let Some([u, v]) = edges.pop() {
            let (Some(&here), Some(&there)) =
                (triangles.owners.get(&[u, v]), triangles.owners.get(&[v, u]))
            else {
                continue;
            };
            let w = triangles.apex(here, [u, v]);
            let z = triangles.apex(there, [u, v]);
            if self.ball_nodes(|slot| point([u, v, w, off, z][slot])) == turn {
                triangles.set(here, [u, z, w]);
                triangles.set(there, [z, v, w]);
                edges.extend([[u, z], [z, v], [v, w], [w, u]]);
            }
        }
        triangles.nodes
    }
    /// Splits the triangle of a facet that holds a point in three, or, where the point is on an
    /// edge, the triangles with that edge in two each.
    ///
    /// The point is on the inner side of an edge where it turns with a node off the plane as the
    /// triangle does.
    fn add_within(&self, triangles: &mut Triangles, node: usize, off: usize, turn: Ordering) {
        let point = |node: usize| (node, &self.points[node]);
        let (index, on) = (0..triangles.nodes.len())
            .find_map(|index| {
                let sided = sides(triangles.nodes[index]).map(|[u, v]| {
                    let side = self.orient_nodes(|slot| point([u, v, node, off][slot]));
                    ([u, v], side)
                });
                sided
                    .into_iter()
                    .all(|(_, side)| side != turn.reverse())
                    .then(|| {
                        let on = sided.into_iter().find(|&(_, side)| side == Ordering::Equal);
                        (index, on.map(|(edge, _)| edge))
                    })
            })
            .expect("a point of a facet is in one of its triangles");
        match on {
            Some([u, v]) => {
                triangles.split([u, v], once(node));
                if triangles.owners.contains_key(&[v, u]) {
                    triangles.split([v, u], once(node))
                }
            }
            None => triangles.divide(index, node),
        }
    }
}
