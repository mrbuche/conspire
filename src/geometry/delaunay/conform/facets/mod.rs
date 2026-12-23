#[cfg(test)]
mod test;

mod mesh;
mod refine;

pub use refine::{FacetReport, Facets};

use self::mesh::FacetMesh;
use super::{super::Split, Constraints, Delaunay, Facet};
use crate::{hash::FxHashMap, math::Tensor};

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
    /// The triangles of each facet with the points on it, each by its nodes in increasing order,
    /// which stay as they are until a point is added to a segment or a facet.
    pub(super) fn tessellated(&self, constraints: &Constraints) -> Vec<Vec<[usize; 3]>> {
        let splits = self.grouped_splits();
        constraints
            .facets
            .iter()
            .map(|facet| {
                let mut triangles = self.facet_triangles(facet, &splits);
                triangles.iter_mut().for_each(|nodes| nodes.sort_unstable());
                triangles
            })
            .collect()
    }
    /// The constrained Delaunay triangulation of a facet with the points that split its segments
    /// and those placed in it, each triangle turning as those of the surface do.
    pub(super) fn facet_triangles(&self, facet: &Facet, splits: &Splits) -> Vec<[usize; 3]> {
        FacetMesh::new(self, facet, splits).into_triangles()
    }
}
