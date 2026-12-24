#[cfg(test)]
mod test;

mod constrained;
mod crossed;
mod facets;
mod interior;
mod recover;
mod refine;
mod segments;
mod shells;
mod wrap;

pub use facets::{FacetReport, Facets};
pub use interior::{MeshRefinement, MeshRefinementReport};
pub use refine::{Interior, InteriorReport, Sizing};
pub use segments::ConformReport;

use super::Delaunay;
use crate::{
    geometry::{Coordinates, mesh::Watertight, predicates::orient3d},
    hash::FxHashSet,
    math::Tensor,
};
use alloc::collections::BTreeMap;
use core::{array::from_fn, cmp::Ordering};

/// What [`Delaunay::conform`] is to keep of a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Boundary {
    /// Every segment and flat facet of the surface.
    Exact,
    /// The sharp edges and flat faces of the surface, with smooth parts within a tolerance. This is
    /// not supported yet, and is [`DelaunayError::Unsupported`](super::DelaunayError::Unsupported).
    Features,
}

/// What of a surface a Delaunay triangulation does not have, as found by
/// [`conformity`](Delaunay::conformity).
///
/// A facet of a surface is a set of its triangles that lie in one plane, joined across their
/// edges, and as large as it can be, such as a face of a box. A segment is an edge between two
/// facets. The edges inside a facet are not asked for: a facet is to be made up of the triangles
/// of its constrained Delaunay triangulation, which has the points that split its segments.
#[derive(Debug, PartialEq)]
pub struct Conformity {
    /// The segments that are not made up of edges of tetrahedra, by their nodes in increasing
    /// order.
    pub segments: Vec<[usize; 2]>,
    /// For each facet that is not made up of faces of tetrahedra, those of its triangles that
    /// are not, by their nodes in increasing order.
    pub facets: Vec<Vec<[usize; 3]>>,
}

impl Conformity {
    /// Whether nothing is missing.
    pub fn is_conforming(&self) -> bool {
        self.segments.is_empty() && self.facets.is_empty()
    }
}

/// What a triangulation does not have of the constraints.
pub(super) struct Absent {
    /// The segments not made up of edges.
    segments: Vec<[usize; 2]>,
    /// The parts of those segments that are not edges.
    pub(super) pieces: FxHashSet<[usize; 2]>,
    /// For each facet, its triangles that are not faces.
    pub(super) facets: Vec<Vec<[usize; 3]>>,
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
    /// The triangles, turning as in the surface, in increasing order of their nodes.
    pub(super) triangles: Vec<[usize; 3]>,
}

/// The three edges of a triangle with its nodes in increasing order.
fn edges([a, b, c]: [usize; 3]) -> [[usize; 2]; 3] {
    [[a, b], [a, c], [b, c]]
}

impl Constraints {
    /// The segments and facets of a closed surface, from its faces and the points that are their
    /// nodes. Whether faces lie in one plane is decided exactly, so faces that rounding has
    /// moved off a plane are separate facets.
    pub(super) fn of(faces: &[[usize; 3]], points: &Coordinates<3>) -> Self {
        let (triangles, turned): (Vec<[usize; 3]>, Vec<[usize; 3]>) = faces
            .iter()
            .map(|&face| {
                let mut nodes = face;
                nodes.sort_unstable();
                (nodes, face)
            })
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .unzip();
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
            facets.push(Facet {
                triangles: members.iter().map(|&member| turned[member]).collect(),
            })
        });
        let segments: Vec<[usize; 2]> = sharing
            .into_iter()
            .filter(|(_, sharing)| {
                sharing.len() != 2 || facet_of[sharing[0]] != facet_of[sharing[1]]
            })
            .map(|(edge, _)| edge)
            .collect();
        Self { segments, facets }
    }
}

impl Delaunay<3> {
    /// The segments and facets of the surface that the tetrahedra do not have, where node `i` of
    /// the surface is point `i`, and any points after those of the surface are not of it.
    ///
    /// A segment is taken with the points that [`conform`](Self::conform) split it by, and a facet
    /// is there if each triangle of its constrained Delaunay triangulation, which has those
    /// points and is found by flipping edges until no node is inside the circle of a triangle,[^1]
    /// is a face of a tetrahedron. Its triangles are taken to lie in one plane only if they do so
    /// exactly, so a flat part of a surface whose nodes rounding has moved off a plane, such as a
    /// face of a box that has been turned, can be several facets, and the edges between them
    /// segments.
    ///
    /// # Panics
    ///
    /// If the points do not begin with the nodes of the surface.
    ///
    /// [^1]: C. L. Lawson, [Mathematical Software III, 161 (1977)](https://doi.org/10.1016/B978-0-12-587260-7.50011-X).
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
        let Absent {
            segments, facets, ..
        } = self.absent(constraints);
        Conformity {
            segments,
            facets: facets
                .into_iter()
                .filter(|missing| !missing.is_empty())
                .collect(),
        }
    }
    /// The parts of the constraints that the tetrahedra do not have.
    pub(super) fn absent(&self, constraints: &Constraints) -> Absent {
        self.absent_of(constraints, &self.tessellated(constraints))
    }
    /// The parts of the constraints that the tetrahedra do not have, with the triangles of the
    /// facets already found.
    fn absent_of(&self, constraints: &Constraints, facets: &[Vec<[usize; 3]>]) -> Absent {
        let splits = self.grouped_splits();
        let pieces = |&[a, b]: &[usize; 2]| -> Vec<[usize; 2]> {
            let mut nodes = vec![a];
            nodes.extend(splits.get(&[a, b]).into_iter().flatten());
            nodes.push(b);
            nodes
                .windows(2)
                .map(|ends| [ends[0].min(ends[1]), ends[0].max(ends[1])])
                .collect()
        };
        let mut edges: FxHashSet<[usize; 2]> =
            constraints.segments.iter().flat_map(pieces).collect();
        let mut faces: FxHashSet<[usize; 3]> = facets.iter().flatten().copied().collect();
        (0..self.elements).for_each(|element| {
            let mut nodes: [usize; 4] = from_fn(|slot| self.nodes(element)[slot]);
            nodes.sort_unstable();
            let [a, b, c, d] = nodes;
            [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]]
                .iter()
                .for_each(|edge| {
                    edges.remove(edge);
                });
            [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]
                .iter()
                .for_each(|face| {
                    faces.remove(face);
                });
        });
        let segments = constraints
            .segments
            .iter()
            .copied()
            .filter(|segment| pieces(segment).iter().any(|piece| edges.contains(piece)))
            .collect();
        let facets = facets
            .iter()
            .map(|triangles| {
                let mut missing: Vec<[usize; 3]> = triangles
                    .iter()
                    .copied()
                    .filter(|triangle| faces.contains(triangle))
                    .collect();
                missing.sort_unstable();
                missing
            })
            .collect();
        Absent {
            segments,
            pieces: edges,
            facets,
        }
    }
}
