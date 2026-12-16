#[cfg(test)]
mod test;

use super::{super::Predicates, Delaunay, Facet};
use crate::{hash::FxHashMap, math::Tensor};
use core::cmp::Ordering;

/// The points that split each segment, in order from its first node to its second.
pub(super) type Splits = FxHashMap<[usize; 2], Vec<usize>>;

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
}

impl Delaunay<3> {
    /// The points that split segments, by segment.
    pub(super) fn splits_by_segment(&self) -> Splits {
        let mut splits = FxHashMap::<[usize; 2], Vec<(f64, usize)>>::default();
        self.splits
            .iter()
            .take(self.points.len())
            .enumerate()
            .filter_map(|(node, split)| split.map(|split| (node, split)))
            .for_each(|(node, split)| {
                splits
                    .entry(split.ends)
                    .or_default()
                    .push((split.fraction, node))
            });
        splits
            .into_iter()
            .map(|(segment, mut points)| {
                points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                (segment, points.into_iter().map(|(_, node)| node).collect())
            })
            .collect()
    }
    /// The constrained Delaunay triangulation of a facet with the points that split its segments,
    /// each triangle turning as those of the surface do.
    ///
    /// It starts from the triangles of the surface, splits those with a segment that has points
    /// on it, and flips edges between two triangles until none has a node of one inside the circle
    /// of the other. The circle is where the plane of the facet cuts the sphere through the
    /// triangle and a node off the plane, so that the tests are those of the tetrahedra, exact and
    /// with the same ties broken the same way.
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
}
