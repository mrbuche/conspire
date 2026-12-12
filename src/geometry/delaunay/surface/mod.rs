#[cfg(test)]
pub(super) mod test;

use super::{Delaunay, finite, quality::circumsphere, refine::key};
use crate::{
    geometry::{Coordinate, solid::SolidOracle},
    hash::{FxHashMap, FxHashSet},
    math::{CrossProduct, Quantity, Tensor, TensorVec},
    units::Length,
};

/// How small the interval that holds the surface is made, against the radius of the ball.
const RESOLUTION: f64 = 1e-9;

/// How far from the same distance to each node a circumcenter can be, against the radius, and be
/// taken as found.
const ACCURACY: f64 = 1e-6;

/// The most times the interval that holds the surface is halved.
const HALVINGS: usize = 200;

/// The center of the sphere through the vertices of a tetrahedron, if it is finite and as far from
/// each vertex as from the first, which it is not if the tetrahedron is so flat that rounding
/// has put it elsewhere.
pub(super) fn circumcenter_of(vertices: &[Coordinate<3>]) -> Option<Coordinate<3>> {
    let (center, radius) = circumsphere(vertices);
    (finite(&center)
        && vertices[1..]
            .iter()
            .all(|vertex| ((&center - vertex).norm() - radius).abs() <= radius * ACCURACY))
    .then_some(center)
}

/// The center of a ball through the nodes of a surface facet that is on the surface, its radius,
/// and its distance from the center of the circle through the nodes.
type Ball = (Coordinate<3>, Quantity<Length>, Quantity<Length>);

/// What is found from the solid for the tetrahedra of a triangulation, and for the pairs of them
/// that share a face, so that it is found once.
///
/// This holds because the points of a tetrahedron do not move, and a tetrahedron is only ever
/// replaced by others, which have other nodes.
#[derive(Default)]
pub(super) struct Found {
    /// The circumcenter of each tetrahedron, by its sorted nodes, and whether it is inside the
    /// solid, for those whose circumcenter is finite.
    sides: FxHashMap<[usize; 4], Option<(Coordinate<3>, bool)>>,
    /// The ball of the facet between two tetrahedra, by their sorted nodes in increasing order,
    /// for those with the surface between their circumcenters.
    balls: FxHashMap<[[usize; 4]; 2], Option<Ball>>,
}

impl Found {
    /// Forgets what is found of the tetrahedra, and the pairs of them, that have been replaced.
    ///
    /// This only frees what can not be asked for again.
    pub(super) fn forget(&mut self, replaced: &FxHashSet<[usize; 4]>) {
        replaced.iter().for_each(|nodes| {
            self.sides.remove(nodes);
        });
        self.balls
            .retain(|pair, _| !pair.iter().any(|nodes| replaced.contains(nodes)));
    }
}

/// Puts the facet with the largest ball first.
pub(super) fn largest_first(facets: &mut [SurfaceFacet]) {
    facets.sort_by(|a, b| {
        b.radius
            .value()
            .total_cmp(&a.radius.value())
            .then_with(|| a.nodes.cmp(&b.nodes))
    });
}

/// A triangle of a Delaunay triangulation that the surface of a solid passes through, with the
/// ball through its nodes that is centered on the surface and has no node inside.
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
    /// The sorted nodes of the two tetrahedra that share the triangle.
    pub tetrahedra: [[usize; 4]; 2],
}

/// What [`Delaunay::refine_surface`] asks of the surface facets, and when it stops.
pub struct SurfaceCriteria {
    /// The smallest angle, in degrees, that a facet may have. Termination is only known for at
    /// most 30, and for surfaces that are smooth.
    pub angle: f64,
    /// The largest radius that the ball of a facet may have.
    pub size: Quantity<Length>,
    /// The largest offset that a facet may have, which is how far the surface can be from it.
    pub distance: Quantity<Length>,
    /// The most points to add.
    pub points: usize,
    /// The most rounds, in each of which every facet that is bad is considered once.
    pub rounds: usize,
}

impl SurfaceCriteria {
    /// Criteria for the angle in degrees, the size and the distance, adding at most the number of
    /// points, in at most 64 rounds.
    pub fn new(
        angle: f64,
        size: Quantity<Length>,
        distance: Quantity<Length>,
        points: usize,
    ) -> Self {
        Self {
            angle,
            size,
            distance,
            points,
            rounds: 64,
        }
    }
}

/// What [`Delaunay::refine_surface`] did.
#[derive(Debug, PartialEq)]
pub struct SurfaceReport {
    /// The number of points added.
    pub added: usize,
    /// The number of rounds.
    pub rounds: usize,
    /// The number of surface facets that do not meet the criteria at the end, which is none unless
    /// it stopped at a limit, or because every ball center left was at a node already.
    pub bad: usize,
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
        (0..self.elements)
            .flat_map(|element| {
                self.neighbors(element)
                    .iter()
                    .enumerate()
                    .filter(move |&(_, &other)| element < other && other < self.elements)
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
        found
            .sides
            .entry(key(self.nodes(element)))
            .or_insert_with(|| {
                let vertices: Vec<Coordinate<3>> = self
                    .nodes(element)
                    .iter()
                    .map(|&node| self.points[node].clone())
                    .collect();
                circumcenter_of(&vertices).map(|center| {
                    let inside = solid.inside(&center);
                    (center, inside)
                })
            })
            .clone()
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
        let tetrahedra = [key(self.nodes(element)), key(self.nodes(other))];
        let pair = if tetrahedra[0] < tetrahedra[1] {
            tetrahedra
        } else {
            [tetrahedra[1], tetrahedra[0]]
        };
        let (center, radius, offset) = found
            .balls
            .entry(pair)
            .or_insert_with(|| self.surface_ball(&nodes, inner, outer, solid))
            .clone()?;
        Some(SurfaceFacet {
            nodes,
            center,
            radius,
            offset,
            tetrahedra,
        })
    }
    /// Adds the center of the ball of each surface facet that does not meet the criteria, the one
    /// with the largest ball first, in rounds, until every facet does or a limit is reached.
    ///
    /// Each point is on the surface, and the surface is found again in each round, as the
    /// triangles that it passes through. A facet is left to the next round if an insertion
    /// before it in the round replaced a tetrahedron beside it. Points can be added outside the
    /// convex hull, which grows to hold them. Nothing is added for a facet whose ball center is
    /// at a node already. The facets that meet the criteria at the end are exactly those that
    /// [`surface_facets`](Self::surface_facets) returns, so it can be found again.
    pub fn refine_surface(
        &mut self,
        solid: &impl SolidOracle,
        criteria: &SurfaceCriteria,
    ) -> SurfaceReport {
        let mut report = SurfaceReport {
            added: 0,
            rounds: 0,
            bad: 0,
        };
        let mut found = Found::default();
        loop {
            let mut bad: Vec<SurfaceFacet> = self
                .facets(solid, &mut found)
                .into_iter()
                .filter(|facet| self.is_bad(facet, criteria))
                .collect();
            report.bad = bad.len();
            if bad.is_empty() || report.rounds == criteria.rounds || report.added == criteria.points
            {
                break;
            }
            report.rounds += 1;
            largest_first(&mut bad);
            let room = criteria.points - report.added;
            let mut destroyed = FxHashSet::default();
            let added = self.insert_centers(bad, room, &mut destroyed, &mut 0);
            found.forget(&destroyed);
            self.put_finite_first();
            report.added += added;
            if added == 0 {
                break;
            }
        }
        report
    }
    /// Adds the center of the ball of each facet, in order, up to a number of them, except for
    /// a facet beside a tetrahedron in the set, which is one that an insertion replaced, and adds
    /// the tetrahedra that each insertion replaces to the set. It returns the number added, and
    /// leaves in `hint` where the last was.
    pub(super) fn insert_centers(
        &mut self,
        facets: Vec<SurfaceFacet>,
        room: usize,
        destroyed: &mut FxHashSet<[usize; 4]>,
        hint: &mut usize,
    ) -> usize {
        let mut added = 0;
        for facet in facets {
            if added == room {
                break;
            }
            if facet
                .tetrahedra
                .iter()
                .any(|nodes| destroyed.contains(nodes))
            {
                continue;
            }
            let node = self.points.len();
            self.points.push(facet.center);
            match self.cavity(node, *hint) {
                Ok(cavity) => {
                    destroyed.extend(
                        cavity
                            .simplices
                            .iter()
                            .map(|&simplex| key(self.nodes(simplex))),
                    );
                    *hint = self.fill(cavity);
                    added += 1;
                }
                Err(_) => {
                    self.points.swap_remove(node);
                }
            }
        }
        added
    }
    pub(super) fn is_bad(&self, facet: &SurfaceFacet, criteria: &SurfaceCriteria) -> bool {
        facet.radius > criteria.size
            || facet.offset > criteria.distance
            || self.smallest_angle(&facet.nodes) < criteria.angle
    }
    /// The smallest angle of a triangle, in degrees.
    fn smallest_angle(&self, nodes: &[usize; 3]) -> f64 {
        let [a, b, c] = nodes.map(|node| &self.points[node]);
        let sides = [(b - c), (c - a), (a - b)].map(|side| side.norm_squared().value());
        (0..3)
            .map(|vertex| {
                let (j, k) = ((vertex + 1) % 3, (vertex + 2) % 3);
                let cosine =
                    (sides[j] + sides[k] - sides[vertex]) / (2.0 * (sides[j] * sides[k]).sqrt());
                cosine.clamp(-1.0, 1.0).acos().to_degrees()
            })
            .fold(f64::INFINITY, f64::min)
    }
    /// The point where the surface crosses the line of points as far from the nodes as each
    /// other, between where the circumcenters are along it, found by halving, its distance to
    /// the nodes, and its distance along the line from the center of the circle through them.
    ///
    /// The line is found from the nodes, which it is more accurately than from the circumcenters
    /// of tetrahedra that are nearly flat.
    fn surface_ball(
        &self,
        nodes: &[usize; 3],
        inner: &Coordinate<3>,
        outer: &Coordinate<3>,
        solid: &impl SolidOracle,
    ) -> Option<Ball> {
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
        if !solid.inside(&at(inner)) || solid.inside(&at(outer)) {
            return None;
        }
        let resolution = (a - &middle).norm() * RESOLUTION;
        for _ in 0..HALVINGS {
            if (outer - inner).abs() <= resolution {
                break;
            }
            let half = (inner + outer) * 0.5;
            if solid.inside(&at(half)) {
                inner = half;
            } else {
                outer = half;
            }
        }
        let along = (inner + outer) * 0.5;
        let center = at(along);
        let radius = (&center - &self.points[nodes[0]]).norm();
        Some((center, radius, along.abs()))
    }
}
