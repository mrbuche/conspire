mod partition;

pub use partition::Partition;

use crate::{
    geometry::{Coordinate, Direction},
    math::{Quantity, Tensor},
    units::{Length, ReciprocalLength},
};

/// A closest boundary point of a solid, with the outward unit normal there.
pub struct Projection {
    /// A point on the boundary of the solid.
    pub point: Coordinate<3>,
    /// The outward unit normal of the boundary at the point.
    pub normal: Direction<3>,
    /// Whether the point is provably the closest boundary point, not only one on the boundary.
    pub exact: bool,
}

/// A solid known through its signed distance, negative inside.
pub trait SolidOracle {
    /// Signed distance from the point to the boundary, negative inside the solid.
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length>;
    /// Whether the point is inside the solid, which is where its signed distance is negative.
    ///
    /// A solid that can tell this without finding the distance should, since only the side of the
    /// boundary is wanted by what meshes it.
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.signed_distance(point) < Quantity::default()
    }
    /// A point on the boundary between a point inside the solid and one outside it, to within the
    /// resolution if it is found by halving, which it is unless the solid can say more directly.
    ///
    /// Where the line between them crosses the boundary more than once, the point is one of them.
    /// The points must be on either side of it, or the point is not on the boundary.
    fn crossing(
        &self,
        inside: &Coordinate<3>,
        outside: &Coordinate<3>,
        resolution: Quantity<Length>,
    ) -> Coordinate<3> {
        halved_crossing(self, inside, outside, resolution)
    }
    /// The largest absolute principal curvature of the boundary at a point on it, if the solid knows
    /// it, which is where the radius of curvature is its reciprocal.
    ///
    /// A solid that does not know it, as this does not, is taken as flat by what asks for a
    /// tolerance as a fraction of the radius of curvature. A solid made of a tessellation knows
    /// it at the nodes, where a node of a crease takes that of the nodes beside it, so a surface
    /// that is only creases and flat faces is flat everywhere, and no such tolerance refines it.
    fn curvature(&self, _point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        None
    }
    /// A boundary point near the point, and the outward unit normal there.
    fn project(&self, point: &Coordinate<3>) -> Option<Projection>;
}

/// The most times that the interval between a point inside and a point outside is halved.
const HALVINGS: usize = 200;

/// The point between one inside the solid and one outside it, found by halving the interval until
/// it is no longer than the resolution, or [`HALVINGS`] times.
pub(crate) fn halved_crossing(
    solid: &(impl SolidOracle + ?Sized),
    inside: &Coordinate<3>,
    outside: &Coordinate<3>,
    resolution: Quantity<Length>,
) -> Coordinate<3> {
    let (mut inner, mut outer) = (inside.clone(), outside.clone());
    for _ in 0..HALVINGS {
        if (&outer - &inner).norm() <= resolution {
            break;
        }
        let half = (&inner + &outer) * 0.5;
        if solid.inside(&half) {
            inner = half;
        } else {
            outer = half;
        }
    }
    (inner + outer) * 0.5
}

pub(crate) type Candidate = Option<(Projection, bool)>;

/// The nearest candidate that survives, which is exact when the operands are and no candidate that
/// does not survive is nearer.
///
/// The distance of each candidate is found once and compared as found, so that the nearest of them
/// is never judged farther than itself by a distance that rounds another way.
pub(crate) fn nearest_surviving(
    query: &Coordinate<3>,
    candidates: impl IntoIterator<Item = Candidate>,
) -> Option<Projection> {
    let candidates: Vec<(Projection, bool, Quantity<Length>)> = candidates
        .into_iter()
        .flatten()
        .map(|(projection, survives)| {
            let distance = (&projection.point - query).norm();
            (projection, survives, distance)
        })
        .collect();
    let nearest = candidates
        .iter()
        .map(|(.., distance)| *distance)
        .min_by(|a, b| a.total_cmp(b))?;
    let operands_exact = candidates.iter().all(|(projection, ..)| projection.exact);
    candidates
        .into_iter()
        .filter(|(_, survives, _)| *survives)
        .min_by(|(.., a), (.., b)| a.total_cmp(b))
        .map(|(projection, _, distance)| Projection {
            exact: operands_exact && distance <= nearest,
            ..projection
        })
}
