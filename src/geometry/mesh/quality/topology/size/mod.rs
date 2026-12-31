#[cfg(test)]
mod test;

use super::adjacency::Tetrahedra;
use crate::{
    geometry::{
        Coordinate, Coordinates,
        delaunay::{circumsphere, shortest_edge},
    },
    math::Quantity,
    units::Length,
};

/// How large the tetrahedra that a change makes can be: with no circumradius over `size`, and, if
/// there is a `ratio`, none over that many times its shortest edge, unless those that they take
/// the place of are.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub(super) size: Quantity<Length>,
    pub(super) ratio: Option<f64>,
}

impl Bounds {
    /// Bounds on the circumradius alone.
    pub(super) fn size(size: Quantity<Length>) -> Self {
        Self { size, ratio: None }
    }
}

/// What a change may make of the tetrahedra that it makes, which is the bounds, widened to the
/// largest of those that it takes out.
#[derive(Clone, Copy, Debug)]
pub(super) struct Caps {
    size: Quantity<Length>,
    ratio: Option<f64>,
}

impl Caps {
    /// Whether a tetrahedron is within the caps, which it is not if it is on a plane.
    pub(super) fn admits(&self, points: [&Coordinate<3>; 4]) -> bool {
        let radius = circumradius(points);
        if !is_within(radius, self.size) {
            return false;
        }
        self.ratio.is_none_or(|cap| {
            let ratio = radius.ratio(shortest_edge(&points)).value();
            ratio.is_finite() && ratio <= cap
        })
    }
}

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
    /// What a change that takes out the tetrahedra in `old` may make of those that it puts in.
    pub(super) fn caps(&self, points: &Coordinates<3>, old: &[usize], bounds: Bounds) -> Caps {
        if self.any_invalid(points, old) {
            return Caps {
                size: Length::meters(f64::INFINITY),
                ratio: None,
            };
        }
        Caps {
            size: Quantity::max(bounds.size, self.largest_of(points, old.iter().copied())),
            ratio: bounds.ratio.map(|limit| {
                old.iter()
                    .map(|&slot| {
                        let corners = self.nodes(slot).map(|node| &points[node]);
                        circumradius(corners).ratio(shortest_edge(&corners)).value()
                    })
                    .filter(|ratio| ratio.is_finite())
                    .fold(limit, f64::max)
            }),
        }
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
