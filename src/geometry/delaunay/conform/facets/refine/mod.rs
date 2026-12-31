#[cfg(test)]
mod test;

use super::{
    super::{
        super::{DelaunayError, Predicates, Split, quality::shortest_edge},
        Constraints,
        segments::{Piece, Splitter},
    },
    Delaunay, FacetMesh,
};
use crate::{
    geometry::Coordinate,
    hash::{FxHashMap, FxHashSet},
    math::{CrossProduct, Tensor},
};
use core::f64::consts::SQRT_2;

/// How close to a side of a triangle of the surface, in its weights, a center is taken to be on it.
const NEAR: f64 = 1e-9;

/// The cosine of the angle between two segments above which their corner is sharp enough that the
/// triangles across it are left, that of 60 degrees.
const ACUTE: f64 = 0.5;

/// How far inside the diametral sphere of a piece a center has to be to split it, as the square of
/// the distance from the sphere against the square of the length, so that a center on the sphere,
/// as at a right angle, is not moved inside by rounding.
const INSIDE: f64 = 1e-12;

/// How far, as a fraction, the distances of two points from a corner can differ and be the same.
const SHELL: f64 = 1e-6;

/// What [`Delaunay::refined_mesh`] is to do to the [facets](super::super::Conformity) of a surface,
/// so that the triangles of the mesh on it are not thin, which matches the shape of the surface.
///
/// A point is added at the center of the circle of a triangle of a facet if the radius of the
/// circle is over a [ratio](Facets::ratio) of the shortest edge of the triangle, as is done in
/// Delaunay refinement, or, where that is inside the diametral sphere of a piece of a segment of
/// the facet, one that splits the piece.[^1] Where the center is outside the facet and in no such
/// sphere, the piece between the triangle and the center is split instead. A triangle whose shortest edge is across a corner
/// where segments meet at a sharp angle, with its ends at one distance from the corner, is left,
/// since splitting it only brings like ones nearer the corner without end.[^2]
///
/// [^1]: J. Ruppert, [J. Algorithms **18**, 548 (1995)](https://doi.org/10.1006/jagm.1995.1021).
/// [^2]: J. R. Shewchuk, [Proc. 14th Ann. Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facets {
    ratio: f64,
    points: usize,
}

impl Default for Facets {
    fn default() -> Self {
        Self {
            ratio: SQRT_2,
            points: 1_000_000,
        }
    }
}

impl Facets {
    /// The default settings: a ratio of the square root of two, which is a smallest angle of 20.7
    /// degrees, and at most one million points.
    pub fn new() -> Self {
        Self::default()
    }
    /// A triangle is refined if the radius of its circle is over this many times its shortest
    /// edge. It has to be at least the square root of two, below which refinement can go on
    /// without end.
    pub fn ratio(mut self, ratio: f64) -> Self {
        self.ratio = ratio;
        self
    }
    /// The most points to add, both inside facets and on segments, though pieces of segments that
    /// are no longer edges are split beyond it.
    pub fn points(mut self, points: usize) -> Self {
        self.points = points;
        self
    }
    /// Whether the ratio is finite and at least the square root of two.
    pub(in super::super) fn is_valid(&self) -> bool {
        self.ratio.is_finite() && self.ratio >= SQRT_2
    }
}

/// What [`Delaunay::refined_mesh`] did to the facets of a surface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FacetReport {
    /// The points added inside facets.
    pub points: usize,
    /// The points added on segments.
    pub splits: usize,
    /// The triangles of facets still over the ratio that are across a sharp corner.
    pub sharp: usize,
    /// The other triangles of facets still over the ratio, which there are none of unless the
    /// limit on points was reached, or a point could not be added.
    pub left: usize,
    /// Whether the limit on points was reached with triangles left to refine.
    pub limited: bool,
}

/// The facets as they are refined, with the segments between them.
struct Refiner<'a> {
    /// The facets and segments of the surface.
    constraints: &'a Constraints,
    /// The triangles of each facet as they are now.
    meshes: Vec<FacetMesh>,
    /// The pieces of the segments, which are split as refinement needs.
    segments: Splitter,
    /// The facets that each segment bounds.
    bounding: FxHashMap<[usize; 2], Vec<usize>>,
    /// What has been done so far.
    report: FacetReport,
    /// The number of points that can still be added for triangles.
    budget: usize,
    /// The largest ratio of the radius of a circle to a shortest edge that is left.
    ratio: f64,
}

impl Delaunay<3> {
    /// Refines the facets as [`Facets`] describes, after the segments are conformed. A segment
    /// with a piece that is not an edge and cannot be split is an error.
    pub(in super::super) fn refine_facets(
        &mut self,
        constraints: &Constraints,
        settings: Facets,
    ) -> Result<FacetReport, DelaunayError> {
        let mut refiner = Refiner::new(self, constraints, settings);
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
        refiner.report.limited = refiner.budget == 0 && !left.is_empty();
        if let Some(&index) = refiner.segments.missing().first() {
            return Err(DelaunayError::UnrecoveredSegment(
                refiner.segments.pieces[index].segment,
            ));
        }
        self.put_finite_first();
        Ok(refiner.report)
    }
}

impl<'a> Refiner<'a> {
    /// The facets and pieces of segments as they are.
    fn new(delaunay: &Delaunay<3>, constraints: &'a Constraints, settings: Facets) -> Self {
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
            budget: settings.points,
            ratio: settings.ratio,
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
                (ratio.is_nan() || ratio > self.ratio).then_some((ratio, facet, triangle))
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
        let mesh = &self.meshes[facet];
        let encroached = mesh
            .outline()
            .filter(|&[u, v]| {
                let [from_u, from_v] = [u, v].map(|node| &points[node] - &center);
                from_u * from_v < (&points[u] - &points[v]).norm_squared() * -INSIDE
            })
            .min_by_key(|&edge| mesh.place(edge));
        if let Some(edge) = encroached {
            return self.split_edge(delaunay, edge);
        }
        let Some((corners, weights)) = self.locate(delaunay, facet, &center) else {
            return self.meshes[facet]
                .blocking(delaunay, triangle, &center)
                .is_some_and(|edge| self.split_edge(delaunay, edge));
        };
        let split = Split::Facet { corners, weights };
        let Some((node, made)) = self.segments.insert(delaunay, split) else {
            return false;
        };
        self.segments.count(delaunay, made);
        self.meshes[facet].insert(delaunay, node, triangle);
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
                let clear = |u: usize, v, weight| {
                    weight > NEAR || !self.bounding.contains_key(&[u.min(v), u.max(v)])
                };
                least >= -NEAR && clear(b, c, 1.0 - s - t) && clear(a, c, s) && clear(a, b, t)
            })
            .map(|(_, corners, weights)| (corners, weights))
    }
    /// Splits the piece of a segment that is an edge of the outline of a facet, returning whether
    /// it was.
    fn split_edge(&mut self, delaunay: &mut Delaunay<3>, edge: [usize; 2]) -> bool {
        let index = self
            .segments
            .piece(edge)
            .expect("an edge of the outline of a facet is a piece of a segment");
        self.split(delaunay, index)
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
    /// Splits the pieces that are not edges until all are, or none can be split.
    fn settle(&mut self, delaunay: &mut Delaunay<3>) {
        loop {
            let mut progressed = false;
            for index in self.segments.missing() {
                progressed |= self.split(delaunay, index);
            }
            if !progressed {
                break;
            }
        }
    }
}
