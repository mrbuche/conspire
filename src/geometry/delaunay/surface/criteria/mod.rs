#[cfg(test)]
mod test;

use super::{super::Delaunay, SurfaceFacet};
use crate::{
    math::{Quantity, Tensor},
    units::{Angle, Dimensionless, Length},
};

/// What [`Delaunay::refine_surface`] asks of the surface facets, and when it stops.
pub struct SurfaceCriteria {
    /// The smallest angle that a facet may have. Termination is only known for at most 30
    /// degrees, and for surfaces that are smooth.
    pub angle: Quantity<Angle>,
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
    /// Criteria for the angle, the size and the distance, adding at most the number of
    /// points, in at most 64 rounds.
    pub fn new(
        angle: Quantity<Angle>,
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
    pub(in super::super) fn is_bad(
        &self,
        facet: &SurfaceFacet,
        criteria: &SurfaceCriteria,
    ) -> bool {
        facet.radius > criteria.size
            || facet.offset > criteria.distance
            || self.smallest_angle(&facet.nodes) < criteria.angle
    }
    /// The smallest angle of a triangle.
    fn smallest_angle(&self, nodes: &[usize; 3]) -> Quantity<Angle> {
        let [a, b, c] = nodes.map(|node| &self.points[node]);
        let sides = [(b - c), (c - a), (a - b)].map(|side| side.norm_squared().value());
        (0..3)
            .map(|vertex| {
                let (j, k) = ((vertex + 1) % 3, (vertex + 2) % 3);
                let cosine =
                    (sides[j] + sides[k] - sides[vertex]) / (2.0 * (sides[j] * sides[k]).sqrt());
                Dimensionless::of(cosine.clamp(-1.0, 1.0)).acos()
            })
            .fold(Angle::radians(f64::INFINITY), Quantity::min)
    }
}
