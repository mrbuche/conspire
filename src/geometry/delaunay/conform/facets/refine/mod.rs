#[cfg(test)]
mod test;

use super::{
    super::{
        super::{Predicates, Split, quality::shortest_edge},
        Constraints,
        segments::{INSIDE, Piece, Splitter},
    },
    Delaunay, FacetMesh,
};
use crate::{
    geometry::Coordinate,
    hash::{FxHashMap, FxHashSet},
    math::{CrossProduct, Tensor},
};
use core::f64::consts::SQRT_2;

/// The largest ratio of the radius of the circle of a triangle to its shortest edge that is left
/// alone, which is a smallest angle of 20.7 degrees.
const RATIO: f64 = SQRT_2;

/// How close to a side of a triangle of the surface, in its weights, a center is taken to be on it.
const NEAR: f64 = 1e-9;

/// The cosine of the angle between two segments above which their corner is sharp enough that the
/// triangles across it are left, that of 60 degrees.
const ACUTE: f64 = 0.5;

/// How far, as a fraction, the distances of two points from a corner can differ and be the same.
const SHELL: f64 = 1e-6;

/// What refining the facets did.
#[derive(Debug, Default, PartialEq)]
pub(in super::super) struct FacetReport {
    /// The number of points added inside facets.
    pub(in super::super) points: usize,
    /// The number of points added on segments.
    pub(in super::super) splits: usize,
    /// The number of triangles of facets still over the ratio that are across a sharp corner.
    pub(in super::super) sharp: usize,
    /// The number of other triangles of facets still over the ratio.
    pub(in super::super) left: usize,
}

/// The facets as they are refined, with the segments between them.
struct Refiner<'a> {
    /// The facets and segments of the surface.
    constraints: &'a Constraints,
    /// The triangles of each facet as they are now.
    meshes: Vec<FacetMesh>,
    /// The pieces of the segments, which are split as they are encroached.
    segments: Splitter,
    /// The facets that each segment bounds.
    bounding: FxHashMap<[usize; 2], Vec<usize>>,
    /// What has been done so far.
    report: FacetReport,
    /// The number of points that can still be added for triangles.
    budget: usize,
}

impl Delaunay<3> {
    /// Adds points inside the facets, and on their segments, until no triangle of a facet is over
    /// the ratio or the limit on points is reached,[^1] after the segments are conformed. Segments
    /// that the points encroach are split even beyond the limit.
    ///
    /// The point for a triangle is the center of its circle, or, where that is inside the
    /// diametral sphere of a piece of a segment of the facet, one that splits the piece.
    ///
    /// A triangle whose shortest edge is across a corner where segments meet at a sharp angle,
    /// with its ends at one distance from the corner, is left, since splitting it only brings
    /// like ones nearer the corner without end.[^2]
    ///
    /// [^1]: J. Ruppert, [J. Algorithms **18**, 548 (1995)](https://doi.org/10.1006/jagm.1995.1021).
    /// [^2]: J. R. Shewchuk, [Proc. 14th Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
    #[cfg_attr(not(test), expect(dead_code))]
    pub(in super::super) fn refine_facets(
        &mut self,
        constraints: &Constraints,
        points: usize,
    ) -> FacetReport {
        let mut refiner = Refiner::new(self, constraints, points);
        refiner.settle(self);
        loop {
            let mut progressed = false;
            for (facet, triangle) in refiner.bad(self) {
                if refiner.budget > 0
                    && refiner.meshes[facet].has(triangle)
                    && refiner.refine(self, facet, triangle)
                {
                    progressed = true;
                    refiner.settle(self);
                }
            }
            if !progressed {
                break;
            }
        }
        let (sharp, left) = refiner
            .over(self)
            .into_iter()
            .partition::<Vec<_>, _>(|&(.., triangle)| refiner.across(self, triangle));
        (refiner.report.sharp, refiner.report.left) = (sharp.len(), left.len());
        self.put_finite_first();
        refiner.report
    }
}

impl<'a> Refiner<'a> {
    /// The facets and pieces of segments as they are.
    fn new(delaunay: &Delaunay<3>, constraints: &'a Constraints, budget: usize) -> Self {
        let splits = delaunay.grouped_splits();
        let meshes = constraints
            .facets
            .iter()
            .map(|facet| FacetMesh::new(delaunay, facet, &splits))
            .collect();
        let mut pieces = Vec::new();
        constraints.segments.iter().for_each(|&segment| {
            let ends: Vec<usize> = [segment[0]]
                .into_iter()
                .chain(splits.get(&segment).into_iter().flatten().copied())
                .chain([segment[1]])
                .collect();
            pieces.extend(ends.windows(2).map(|ends| Piece {
                ends: [ends[0], ends[1]],
                segment,
            }))
        });
        let segments: FxHashSet<[usize; 2]> = constraints.segments.iter().copied().collect();
        let mut bounding = FxHashMap::<[usize; 2], Vec<usize>>::default();
        constraints
            .facets
            .iter()
            .enumerate()
            .for_each(|(index, facet)| {
                facet.triangles.iter().for_each(|&[a, b, c]| {
                    [[a, b], [b, c], [c, a]].into_iter().for_each(|[u, v]| {
                        let edge = [u.min(v), u.max(v)];
                        if segments.contains(&edge) {
                            bounding.entry(edge).or_default().push(index)
                        }
                    })
                })
            });
        Self {
            constraints,
            meshes,
            segments: Splitter::new(delaunay, pieces),
            bounding,
            report: FacetReport::default(),
            budget,
        }
    }
    /// The triangles of the facets to be refined, worst first.
    fn bad(&self, delaunay: &Delaunay<3>) -> Vec<(usize, [usize; 3])> {
        let mut bad = self.over(delaunay);
        bad.retain(|&(.., triangle)| !self.across(delaunay, triangle));
        bad.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        bad.into_iter()
            .map(|(_, facet, triangle)| (facet, triangle))
            .collect()
    }
    /// The triangles of the facets that are over the ratio, with their ratios and facets.
    fn over(&self, delaunay: &Delaunay<3>) -> Vec<(f64, usize, [usize; 3])> {
        self.meshes
            .iter()
            .enumerate()
            .flat_map(|(facet, mesh)| {
                mesh.triangles()
                    .iter()
                    .map(move |&triangle| (facet, triangle))
            })
            .filter_map(|(facet, triangle)| {
                let corners = triangle.map(|node| &delaunay.points()[node]);
                let (_, radius) = Delaunay::face_sphere(corners);
                let ratio = radius.ratio(shortest_edge(&corners)).value();
                (ratio > RATIO).then_some((ratio, facet, triangle))
            })
            .collect()
    }
    /// Whether the shortest edge of a triangle has its ends on two segments that leave a corner at
    /// a sharp angle, at one distance from it.
    fn across(&self, delaunay: &Delaunay<3>, [a, b, c]: [usize; 3]) -> bool {
        let points = delaunay.points();
        let length = |[u, v]: [usize; 2]| (&points[u] - &points[v]).norm();
        let [u, v] = [[b, c], [c, a]].into_iter().fold([a, b], |short, edge| {
            if length(edge) < length(short) {
                edge
            } else {
                short
            }
        });
        let segment = |node| match delaunay.splits.get(node).copied().flatten() {
            Some(Split::Segment { ends, .. }) => Some(ends),
            _ => None,
        };
        let (Some(first), Some(second)) = (segment(u), segment(v)) else {
            return false;
        };
        let Some(&corner) = first.iter().find(|end| second.contains(end)) else {
            return false;
        };
        let [from_u, from_v] = [u, v].map(|node| &points[node] - &points[corner]);
        let (far_u, far_v) = (from_u.norm(), from_v.norm());
        &from_u * &from_v > far_u * far_v * ACUTE
            && (far_u.ratio(far_v).value() - 1.0).abs() < SHELL
    }
    /// Adds the point for a triangle, returning whether one was.
    fn refine(&mut self, delaunay: &mut Delaunay<3>, facet: usize, triangle: [usize; 3]) -> bool {
        let points = delaunay.points();
        let (center, _) = Delaunay::face_sphere(triangle.map(|node| &points[node]));
        let encroached = self.meshes[facet].outline().find(|&[u, v]| {
            let [from_u, from_v] = [u, v].map(|node| &points[node] - &center);
            from_u * from_v < (&points[u] - &points[v]).norm_squared() * -INSIDE
        });
        if let Some(edge) = encroached {
            let index = self
                .segments
                .piece(edge)
                .expect("an edge of the outline of a facet is a piece of a segment");
            return self.split(delaunay, index);
        }
        let Some((corners, weights)) = self.locate(delaunay, facet, &center) else {
            return false;
        };
        let split = Split::Facet { corners, weights };
        let Some((node, made)) = self.segments.insert(delaunay, split) else {
            return false;
        };
        self.segments.count(delaunay, made);
        self.meshes[facet].insert(delaunay, node);
        self.report.points += 1;
        self.budget -= 1;
        true
    }
    /// The triangle of the surface in a facet that holds a point of its plane, with the weights of
    /// the point in it, or none if the point is not inside the facet and clear of its segments.
    fn locate(
        &self,
        delaunay: &Delaunay<3>,
        facet: usize,
        point: &Coordinate<3>,
    ) -> Option<([usize; 3], [f64; 2])> {
        let points = delaunay.points();
        self.constraints.facets[facet]
            .triangles
            .iter()
            .map(|&corners| {
                let [a, b, c] = corners.map(|node| &points[node]);
                let (to_b, to_c, to_point) = (b - a, c - a, point - a);
                let normal = (&to_b).cross(&to_c);
                let square = normal.norm_squared();
                let s = ((&to_point).cross(&to_c) * &normal).ratio(square).value();
                let t = ((&to_b).cross(&to_point) * &normal).ratio(square).value();
                (s.min(t).min(1.0 - s - t), corners, [s, t])
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|&(least, [a, b, c], [s, t])| {
                let sides = [([b, c], 1.0 - s - t), ([a, c], s), ([a, b], t)];
                least >= -NEAR
                    && sides.into_iter().all(|([u, v], weight)| {
                        weight > NEAR || !self.bounding.contains_key(&[u.min(v), u.max(v)])
                    })
            })
            .map(|(_, corners, weights)| (corners, weights))
    }
    /// Splits a piece of a segment and the facets that it bounds, returning whether it was.
    fn split(&mut self, delaunay: &mut Delaunay<3>, index: usize) -> bool {
        let Piece { ends, segment } = self.segments.pieces[index];
        let Some(node) = self.segments.split(delaunay, index) else {
            return false;
        };
        for &facet in &self.bounding[&segment] {
            self.meshes[facet].split_edge(delaunay, ends, node)
        }
        self.report.splits += 1;
        self.budget = self.budget.saturating_sub(1);
        true
    }
    /// Splits the pieces that are encroached until none is, or none can be.
    fn settle(&mut self, delaunay: &mut Delaunay<3>) {
        loop {
            let mut progressed = false;
            for index in self.segments.bad() {
                progressed |= self.split(delaunay, index);
            }
            if !progressed {
                break;
            }
        }
    }
}
