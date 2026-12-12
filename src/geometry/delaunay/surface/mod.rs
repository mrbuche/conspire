#[cfg(test)]
mod test;

use super::{Delaunay, finite};
use crate::{
    geometry::{Coordinate, solid::SolidOracle},
    math::{CrossProduct, Quantity, Tensor},
    units::Length,
};

/// How small the interval that holds the surface is made, against the radius of the ball.
const RESOLUTION: f64 = 1e-9;

/// The most times the interval that holds the surface is halved.
const HALVINGS: usize = 200;

/// A triangle of a Delaunay triangulation that the surface of a solid passes through, with the
/// ball through its nodes that is centered on the surface and has no node inside.
pub struct SurfaceFacet {
    /// The nodes of the triangle, in increasing order.
    pub nodes: [usize; 3],
    /// The center of the ball, which is on the surface.
    pub center: Coordinate<3>,
    /// The radius of the ball, which is its distance to each of the nodes.
    pub radius: Quantity<Length>,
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
    /// which one has a circumcenter that is not finite, because it is flat, is not included.
    pub fn surface_facets(&self, solid: &impl SolidOracle) -> Vec<SurfaceFacet> {
        let centers: Vec<Option<(Coordinate<3>, bool)>> = (0..self.elements)
            .map(|element| {
                let center = self.circumcenter(element);
                finite(&center).then(|| {
                    let inside = solid.signed_distance(&center) < Quantity::default();
                    (center, inside)
                })
            })
            .collect();
        (0..self.elements)
            .flat_map(|element| {
                self.neighbors(element)
                    .iter()
                    .enumerate()
                    .filter(move |&(_, &other)| element < other && other < self.elements)
                    .map(move |(slot, &other)| (element, slot, other))
            })
            .filter_map(|(element, slot, other)| {
                let ((one, inside), (two, _)) = match (&centers[element], &centers[other]) {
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
                let (inner, outer) = if *inside { (one, two) } else { (two, one) };
                let (center, radius) = self.surface_ball(&nodes, inner, outer, solid);
                Some(SurfaceFacet {
                    nodes,
                    center,
                    radius,
                })
            })
            .collect()
    }
    /// The point where the surface crosses the line of points as far from the nodes as each
    /// other, between where the circumcenters are along it, found by halving, and its distance to
    /// the nodes.
    ///
    /// The line is found from the nodes, which it is more accurately than from the circumcenters
    /// of tetrahedra that are nearly flat.
    fn surface_ball(
        &self,
        nodes: &[usize; 3],
        inner: &Coordinate<3>,
        outer: &Coordinate<3>,
        solid: &impl SolidOracle,
    ) -> (Coordinate<3>, Quantity<Length>) {
        let [a, b, c] = nodes.map(|node| &self.points[node]);
        let (u, v) = (b - a, c - a);
        let w = u.cross(&v);
        let normal = w.normalized();
        let middle = a
            + ((v.cross(&normal) * u.norm_squared() + normal.cross(&u) * v.norm_squared())
                / (w.norm() * 2.0));
        let along = |point: &Coordinate<3>| (point - &middle) * &normal;
        let at = |t: Quantity<Length>| &middle + &normal * t;
        let (mut inner, mut outer) = (along(inner), along(outer));
        let resolution = (a - &middle).norm() * RESOLUTION;
        for _ in 0..HALVINGS {
            if (outer - inner).abs() <= resolution {
                break;
            }
            let half = (inner + outer) * 0.5;
            if solid.signed_distance(&at(half)) < Quantity::default() {
                inner = half;
            } else {
                outer = half;
            }
        }
        let center = at((inner + outer) * 0.5);
        let radius = (&center - &self.points[nodes[0]]).norm();
        (center, radius)
    }
}
