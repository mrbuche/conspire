#[cfg(test)]
mod test;

use super::{super::Delaunay, SurfaceFacet};
use crate::{
    geometry::mesh::differential::sizing::Tolerance,
    math::{Quantity, Tensor},
    units::{Angle, Dimensionless, Length, ReciprocalLength},
};

/// What [`Delaunay::refine_surface`] asks of the surface facets, and when it stops.
pub struct SurfaceCriteria {
    /// The smallest angle that a facet may have. Termination is only known for at most 30
    /// degrees, and for surfaces that are smooth.
    pub angle: Quantity<Angle>,
    /// The largest radius that the ball of a facet may have.
    pub size: Quantity<Length>,
    /// The largest offset that a facet may have, which is how far the surface can be from it, as a
    /// length or as a fraction of the radius of curvature of the surface where its ball is.
    ///
    /// A fraction is asked of a solid that [knows its curvature](crate::geometry::oracle::SolidOracle::curvature), and a
    /// facet where the solid does not is taken as flat there, which any offset meets. A tessellation
    /// knows it at its nodes, where a node of a crease takes that of the nodes beside it, so a
    /// surface of flat faces and creases only is flat everywhere to a fraction.
    pub distance: Tolerance,
    /// The most points to add.
    pub points: usize,
    /// The most rounds, in each of which every facet that is bad is considered once.
    pub rounds: usize,
}

impl SurfaceCriteria {
    /// Criteria for the angle, the size and the distance, which is a length or a
    /// [`Tolerance`], adding at most the number of points, in at most 64 rounds.
    pub fn new(
        angle: Quantity<Angle>,
        size: Quantity<Length>,
        distance: impl Into<Tolerance>,
        points: usize,
    ) -> Self {
        Self {
            angle,
            size,
            distance: distance.into(),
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

impl SurfaceCriteria {
    /// Whether the distance is a fraction of the radius of curvature, so that the curvature of
    /// the surface is to be found.
    pub(in super::super) fn is_relative(&self) -> bool {
        matches!(self.distance, Tolerance::Relative(_))
    }
    /// The largest offset that a facet may have where the surface has the curvature.
    pub(in super::super) fn limit(
        &self,
        curvature: Quantity<ReciprocalLength>,
    ) -> Quantity<Length> {
        match self.distance {
            Tolerance::Absolute(distance) => distance,
            Tolerance::Relative(fraction) if curvature > Quantity::default() => {
                fraction / curvature
            }
            Tolerance::Relative(_) => Quantity::new(f64::INFINITY),
        }
    }
}

impl Delaunay<3> {
    pub(in super::super) fn is_bad(
        &self,
        facet: &SurfaceFacet,
        criteria: &SurfaceCriteria,
    ) -> bool {
        facet.radius > criteria.size
            || facet.offset > criteria.limit(facet.curvature)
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
