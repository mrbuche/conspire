#[cfg(test)]
mod test;

use super::adjacency::Tetrahedra;
use crate::{
    geometry::{Coordinate, Coordinates, delaunay::circumsphere},
    math::Quantity,
    units::Length,
};

/// The radius of the sphere through four points, which is not finite if they are on a plane.
pub(super) fn circumradius(points: [&Coordinate<3>; 4]) -> Quantity<Length> {
    circumsphere(&points).1
}

/// Whether a radius is finite and no larger than a cap.
pub(super) fn is_within(radius: Quantity<Length>, cap: Quantity<Length>) -> bool {
    radius.value().is_finite() && radius <= cap
}

impl Tetrahedra {
    /// The largest circumradius of the tetrahedra, leaving out those that are on a plane.
    pub(super) fn largest_circumradius(&self, points: &Coordinates<3>) -> Quantity<Length> {
        self.largest_of(points, self.slots())
    }
    /// The most that a change may make the circumradius of a tetrahedron, which is the limit,
    /// or the largest circumradius of those it takes out if one of them is over the limit.
    pub(super) fn cap(
        &self,
        points: &Coordinates<3>,
        old: impl Iterator<Item = usize>,
        limit: Quantity<Length>,
    ) -> Quantity<Length> {
        Quantity::max(limit, self.largest_of(points, old))
    }
    fn largest_of(
        &self,
        points: &Coordinates<3>,
        slots: impl Iterator<Item = usize>,
    ) -> Quantity<Length> {
        slots
            .map(|slot| circumradius(self.nodes(slot).map(|node| &points[node])))
            .filter(|radius| radius.value().is_finite())
            .fold(Length::meters(0.0), Quantity::max)
    }
}
