#[cfg(test)]
mod test;

mod segments;

pub use segments::ConformReport;

use super::Delaunay;
use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::Watertight,
        predicates::{orient2d_planar, orient3d},
    },
    hash::{FxHashMap, FxHashSet},
    math::{CrossProduct, Tensor},
};
use alloc::collections::{BTreeMap, BTreeSet};
use core::{array::from_fn, cmp::Ordering};

/// What [`Delaunay::conform`] is to keep of a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Boundary {
    /// Every segment and flat facet of the surface.
    Exact,
    /// The sharp edges and flat faces of the surface, with smooth parts within a tolerance.
    Features,
}

/// What of a surface a Delaunay triangulation does not have, as found by
/// [`conformity`](Delaunay::conformity).
///
/// A facet of a surface is a set of its triangles that lie in one plane, joined across their
/// edges, and as large as it can be, such as a face of a box. A segment is an edge between two
/// facets. The edges inside a facet are not asked for.
#[derive(Debug, PartialEq)]
pub struct Conformity {
    /// The segments that no tetrahedron has, by their nodes in increasing order.
    pub segments: Vec<[usize; 2]>,
    /// The facets that are not made up of faces of tetrahedra, each as its triangles in the
    /// surface, by their nodes in increasing order.
    pub facets: Vec<Vec<[usize; 3]>>,
}

impl Conformity {
    /// Whether nothing is missing.
    pub fn is_conforming(&self) -> bool {
        self.segments.is_empty() && self.facets.is_empty()
    }
}

/// The segments and facets that a triangulation is to have.
pub(super) struct Constraints {
    /// The edges between facets, each by its two nodes in increasing order, in increasing order.
    pub(super) segments: Vec<[usize; 2]>,
    /// The facets, in the order of their first triangles.
    pub(super) facets: Vec<Facet>,
}

/// The triangles of a surface that lie in one plane and are joined across their edges.
pub(super) struct Facet {
    /// The triangles, each by its three nodes in increasing order, in increasing order.
    pub(super) triangles: Vec<[usize; 3]>,
    /// The segments that bound it.
    boundary: FxHashSet<[usize; 2]>,
    /// The axis along which its normal is largest, which is left out to see it in two dimensions.
    axis: usize,
}

/// The three edges of a triangle with its nodes in increasing order.
fn edges([a, b, c]: [usize; 3]) -> [[usize; 2]; 3] {
    [[a, b], [a, c], [b, c]]
}

/// A point seen along an axis.
fn planar(point: &Coordinate<3>, axis: usize) -> [f64; 2] {
    [point[(axis + 1) % 3].value(), point[(axis + 2) % 3].value()]
}

impl Constraints {
    /// The segments and facets of a closed surface, from its faces and the points that are their
    /// nodes. Whether faces lie in one plane is decided exactly, so faces that rounding has
    /// moved off a plane are separate facets.
    pub(super) fn of(faces: &[[usize; 3]], points: &Coordinates<3>) -> Self {
        let triangles: Vec<[usize; 3]> = faces
            .iter()
            .map(|&face| {
                let mut nodes = face;
                nodes.sort_unstable();
                nodes
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut sharing = BTreeMap::<[usize; 2], Vec<usize>>::new();
        triangles.iter().enumerate().for_each(|(index, &triangle)| {
            edges(triangle)
                .into_iter()
                .for_each(|edge| sharing.entry(edge).or_default().push(index))
        });
        let coplanar = |triangle: [usize; 3], other: [usize; 3]| {
            let [a, b, c] = triangle.map(|node| &points[node]);
            other
                .iter()
                .all(|&node| orient3d(a, b, c, &points[node]) == Ordering::Equal)
        };
        let mut facet_of = vec![usize::MAX; triangles.len()];
        let mut facets = Vec::new();
        (0..triangles.len()).for_each(|first| {
            if facet_of[first] != usize::MAX {
                return;
            }
            facet_of[first] = facets.len();
            let mut members = vec![first];
            let mut next = 0;
            while let Some(&member) = members.get(next) {
                next += 1;
                edges(triangles[member]).iter().for_each(|edge| {
                    sharing[edge].iter().for_each(|&other| {
                        if facet_of[other] == usize::MAX
                            && coplanar(triangles[member], triangles[other])
                        {
                            facet_of[other] = facets.len();
                            members.push(other)
                        }
                    })
                })
            }
            members.sort_unstable();
            let [a, b, c] = triangles[first].map(|node| &points[node]);
            let normal = (b - a).cross(c - a);
            let axis = (0..3)
                .max_by(|&i, &j| normal[i].value().abs().total_cmp(&normal[j].value().abs()))
                .expect("there are axes");
            facets.push(Facet {
                triangles: members.iter().map(|&member| triangles[member]).collect(),
                boundary: FxHashSet::default(),
                axis,
            })
        });
        let segments: Vec<[usize; 2]> = sharing
            .into_iter()
            .filter(|(_, sharing)| {
                sharing.len() != 2 || facet_of[sharing[0]] != facet_of[sharing[1]]
            })
            .map(|(edge, sharing)| {
                sharing.iter().for_each(|&triangle| {
                    facets[facet_of[triangle]].boundary.insert(edge);
                });
                edge
            })
            .collect();
        Self { segments, facets }
    }
}

impl Facet {
    /// Whether a point in the plane of the facet, not on an edge of its triangles, is in it.
    fn contains(&self, point: &Coordinate<3>, points: &Coordinates<3>) -> bool {
        let point = planar(point, self.axis);
        self.triangles.iter().any(|triangle| {
            let [a, b, c] = triangle.map(|node| planar(&points[node], self.axis));
            let sides = [
                orient2d_planar(a, b, point),
                orient2d_planar(b, c, point),
                orient2d_planar(c, a, point),
            ];
            !(sides.contains(&Ordering::Less) && sides.contains(&Ordering::Greater))
        })
    }
    /// Whether faces in its plane and in it cover it, which they do if each of its segments is
    /// an edge of one of them and each other edge of theirs is an edge of two.
    fn covered_by(&self, faces: &FxHashSet<[usize; 3]>) -> bool {
        let mut counts = FxHashMap::<[usize; 2], usize>::default();
        faces.iter().for_each(|&face| {
            edges(face)
                .into_iter()
                .for_each(|edge| *counts.entry(edge).or_default() += 1)
        });
        self.boundary.iter().all(|edge| counts.contains_key(edge))
            && counts
                .iter()
                .all(|(edge, &count)| count == if self.boundary.contains(edge) { 1 } else { 2 })
    }
}

impl Delaunay<3> {
    /// The segments and facets of the surface that the tetrahedra do not have, where node `i` of
    /// the surface is point `i`, and any points after those of the surface are not of it.
    ///
    /// A facet is there if faces of tetrahedra whose nodes are its own cover it, whichever edges
    /// they have inside it. Its triangles are taken to lie in one plane only if they do so
    /// exactly, so a flat part of a surface whose nodes rounding has moved off a plane, such as a
    /// face of a box that has been turned, can be several facets, and the edges between them
    /// segments.
    ///
    /// # Panics
    ///
    /// If the points do not begin with the nodes of the surface.
    pub fn conformity(&self, surface: &Watertight) -> Conformity {
        self.assert_begins_with(surface);
        let nodes = surface.mesh().coordinates();
        self.missing(&Constraints::of(surface.faces(), nodes))
    }
    /// Panics unless the points begin with the nodes of the surface.
    fn assert_begins_with(&self, surface: &Watertight) {
        let nodes = surface.mesh().coordinates();
        assert!(
            nodes.len() <= self.points.len()
                && nodes
                    .iter()
                    .zip(&self.points)
                    .all(|(node, point)| (0..3).all(|axis| node[axis] == point[axis])),
            "the points do not begin with the nodes of the surface"
        );
    }
    /// The constraints that the tetrahedra do not have.
    pub(super) fn missing(&self, constraints: &Constraints) -> Conformity {
        let mut segments: FxHashSet<[usize; 2]> = constraints.segments.iter().copied().collect();
        let mut facets_of = FxHashMap::<usize, BTreeSet<usize>>::default();
        constraints
            .facets
            .iter()
            .enumerate()
            .for_each(|(index, facet)| {
                facet.triangles.iter().flatten().for_each(|&node| {
                    facets_of.entry(node).or_default().insert(index);
                })
            });
        let mut faces = vec![FxHashSet::default(); constraints.facets.len()];
        (0..self.elements).for_each(|element| {
            let mut nodes: [usize; 4] = from_fn(|slot| self.nodes(element)[slot]);
            nodes.sort_unstable();
            let [a, b, c, d] = nodes;
            [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]]
                .iter()
                .for_each(|segment| {
                    segments.remove(segment);
                });
            [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]
                .into_iter()
                .for_each(|face| {
                    let [Some(first), Some(second), Some(third)] =
                        face.map(|node| facets_of.get(&node))
                    else {
                        return;
                    };
                    first
                        .iter()
                        .filter(|&index| second.contains(index) && third.contains(index))
                        .for_each(|&index| {
                            let [a, b, c] = face.map(|node| &self.points[node]);
                            let middle = (a + b) * (1.0 / 3.0) + c * (1.0 / 3.0);
                            if constraints.facets[index].contains(&middle, &self.points) {
                                faces[index].insert(face);
                            }
                        })
                });
        });
        Conformity {
            segments: constraints
                .segments
                .iter()
                .copied()
                .filter(|segment| segments.contains(segment))
                .collect(),
            facets: constraints
                .facets
                .iter()
                .zip(&faces)
                .filter(|(facet, faces)| !facet.covered_by(faces))
                .map(|(facet, _)| facet.triangles.clone())
                .collect(),
        }
    }
}
