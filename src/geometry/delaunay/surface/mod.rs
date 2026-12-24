#[cfg(test)]
pub(super) mod test;

mod criteria;
mod refine;

pub use criteria::{SurfaceCriteria, SurfaceReport};
pub(super) use refine::largest_first;

use super::{Delaunay, found::Found, quality::circumcenter_of};
use crate::{
    geometry::{Coordinate, oracle::SolidOracle},
    math::{CrossProduct, Quantity, Tensor},
    units::{Length, ReciprocalLength},
};

/// How small the interval that holds the surface is made, against the radius of the ball.
const RESOLUTION: f64 = 1e-9;

/// How near a circumcenter its projection onto the line of the ball centers is, against the radius
/// of the circle through the nodes, to be taken as the same point, on the same side of the surface.
const AGREEMENT: f64 = 1e-12;

/// The center of the ball of a facet, its radius, and its distance from the center of the circle.
type Circle = (Coordinate<3>, Quantity<Length>, Quantity<Length>);

/// A triangle of a Delaunay triangulation that the surface of a solid passes through, with the
/// ball through its nodes that is centered on the surface and has no node inside.
#[derive(Clone)]
pub struct SurfaceFacet {
    /// The nodes of the triangle, in increasing order.
    pub nodes: [usize; 3],
    /// The center of the ball, which is on the surface.
    pub center: Coordinate<3>,
    /// The radius of the ball, which is its distance to each of the nodes.
    pub radius: Quantity<Length>,
    /// The distance from the center of the circle through the nodes to the center of the ball,
    /// which is how far the surface is from the triangle, to first order.
    pub offset: Quantity<Length>,
    /// The largest absolute principal curvature of the surface at the center of the ball. It is
    /// zero where the solid does not know it, and it is only found while refining with a
    /// tolerance as a fraction of the radius of curvature, so it is zero in what
    /// [`surface_facets`](Delaunay::surface_facets) returns.
    pub curvature: Quantity<ReciprocalLength>,
    /// The slots of the two tetrahedra that share the triangle, with their generations.
    pub(super) slots: [(usize, u32); 2],
}

impl Delaunay<3> {
    /// The triangles between two tetrahedra whose circumcenters are on opposite sides of the
    /// surface of the solid, with the ball that each has centered on the surface.
    ///
    /// These are the faces on the boundary of what [`carve`](Self::carve) keeps, other than those
    /// on the hull, which have no tetrahedron beyond them to compare. The ball is centered where
    /// the surface crosses the line of points that are as far from the three nodes as each
    /// other, between the circumcenters of the two tetrahedra, so no other node is inside it.
    /// Where it crosses more than once, the ball is one of them. A triangle between tetrahedra of
    /// which one is so flat that its circumcenter is not found to be the same distance from its nodes,
    /// to within rounding, is not included, nor is one where the surface is not found between
    /// the circumcenters along the line of the ball centers.
    pub fn surface_facets(&self, solid: &impl SolidOracle) -> Vec<SurfaceFacet> {
        self.facets(solid, &mut Found::default())
    }
    /// The surface facets, with what is found of the tetrahedra and their pairs kept in `found`.
    pub(super) fn facets(&self, solid: &impl SolidOracle, found: &mut Found) -> Vec<SurfaceFacet> {
        (0..self.len())
            .filter(|&element| self.is_finite(element))
            .flat_map(|element| {
                self.neighbors(element)
                    .iter()
                    .enumerate()
                    .filter(move |&(_, &other)| element < other && self.is_finite(other))
                    .map(move |(slot, &other)| (element, slot, other))
            })
            .filter_map(|(element, slot, other)| self.facet(element, slot, other, solid, found))
            .collect()
    }
    /// The circumcenter of a finite tetrahedron, which can be one that an insertion has added, and
    /// whether it is inside the solid, which is not found again for the same nodes, and is not there
    /// if the circumcenter is not found.
    pub(super) fn side(
        &self,
        element: usize,
        solid: &impl SolidOracle,
        found: &mut Found,
    ) -> Option<(Coordinate<3>, bool)> {
        if found.sides.len() < self.len() {
            found.sides.resize(self.len(), (0, None));
        }
        let generation = self.generation[element];
        if found.sides[element].0 != generation {
            let side = circumcenter_of(&self.corners(element)).map(|center| {
                let inside = solid.inside(&center);
                (center, inside)
            });
            found.sides[element] = (generation, side);
        }
        found.sides[element].1.clone()
    }
    /// The surface facet that is the face of a tetrahedron opposite a node, if there is one,
    /// which is if the tetrahedron beyond it is finite as well, and the circumcenters of both are
    /// found and on opposite sides of the surface, and the surface is between them along the line
    /// of the ball centers.
    pub(super) fn facet(
        &self,
        element: usize,
        slot: usize,
        other: usize,
        solid: &impl SolidOracle,
        found: &mut Found,
    ) -> Option<SurfaceFacet> {
        if self.infinite(element).is_some() || self.infinite(other).is_some() {
            return None;
        }
        let ((one, inside), (two, _)) = match (
            self.side(element, solid, found),
            self.side(other, solid, found),
        ) {
            (Some(one), Some(two)) if one.1 != two.1 => (one, two),
            _ => return None,
        };
        let mut nodes = [0; 3];
        self.nodes(element)
            .iter()
            .enumerate()
            .filter(|&(position, _)| position != slot)
            .zip(nodes.iter_mut())
            .for_each(|((_, &node), entry)| *entry = node);
        nodes.sort_unstable();
        let (inner, outer) = if inside { (&one, &two) } else { (&two, &one) };
        let (low, high) = if element < other {
            (element, other)
        } else {
            (other, element)
        };
        let place = self
            .neighbors(low)
            .iter()
            .position(|&neighbor| neighbor == high)
            .expect("the neighbor does not point back");
        if found.balls.len() < 4 * self.len() {
            found
                .balls
                .resize(4 * self.len(), (usize::MAX, [0; 2], None));
        }
        let generations = [self.generation[low], self.generation[high]];
        let kept = &mut found.balls[4 * low + place];
        if kept.0 != high || kept.1 != generations {
            let curved = found.curvature;
            *kept = (
                high,
                generations,
                self.surface_ball(&nodes, inner, outer, solid)
                    .map(|(center, radius, offset)| {
                        let curvature = if curved {
                            solid.curvature(&center).unwrap_or_default()
                        } else {
                            Quantity::default()
                        };
                        (center, radius, offset, curvature)
                    }),
            );
        }
        let (center, radius, offset, curvature) = kept.2.clone()?;
        Some(SurfaceFacet {
            nodes,
            center,
            radius,
            offset,
            curvature,
            slots: [
                (element, self.generation[element]),
                (other, self.generation[other]),
            ],
        })
    }
    /// The point where the surface crosses the line of points as far from the nodes as each
    /// other, between where the circumcenters are along it, found by the solid, its distance to
    /// the nodes, and its distance along the line from the center of the circle through them.
    ///
    /// The line is found from the nodes, which it is more accurately than from the circumcenters
    /// of tetrahedra that are nearly flat. The circumcenters, which are inside and outside the
    /// solid, are moved to the line, and the solid is asked about one only if it moves, since it is
    /// on the line to within rounding unless the tetrahedron is nearly flat.
    fn surface_ball(
        &self,
        nodes: &[usize; 3],
        inner: &Coordinate<3>,
        outer: &Coordinate<3>,
        solid: &impl SolidOracle,
    ) -> Option<Circle> {
        let [a, b, c] = nodes.map(|node| &self.points[node]);
        let (u, v) = (b - a, c - a);
        let w = u.cross(&v);
        let normal = w.normalized();
        let middle = a
            + ((v.cross(&normal) * u.norm_squared() + normal.cross(&u) * v.norm_squared())
                / (w.norm() * 2.0));
        let along = |point: &Coordinate<3>| (point - &middle) * &normal;
        let at = |t: Quantity<Length>| &middle + &normal * t;
        let circle = (a - &middle).norm();
        let (projected_inner, projected_outer) = (at(along(inner)), at(along(outer)));
        let agrees = |point: &Coordinate<3>, projected: &Coordinate<3>| {
            (projected - point).norm() <= circle * AGREEMENT
        };
        if !(agrees(inner, &projected_inner) || solid.inside(&projected_inner))
            || !(agrees(outer, &projected_outer) || !solid.inside(&projected_outer))
        {
            return None;
        }
        let (inner, outer) = (projected_inner, projected_outer);
        let resolution = circle * RESOLUTION;
        let along = along(&solid.crossing(&inner, &outer, resolution));
        let center = at(along);
        let radius = (&center - &self.points[nodes[0]]).norm();
        Some((center, radius, along.abs()))
    }
}
