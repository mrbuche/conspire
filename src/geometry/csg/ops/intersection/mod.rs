#[cfg(test)]
mod test;

use crate::geometry::csg::{HalfSpaces, ToHalfSpaces};
use crate::{
    geometry::{
        Coordinate,
        oracle::{Projection, SolidOracle, SurfaceOracle, nearest_surviving},
    },
    math::Quantity,
    units::{Length, ReciprocalLength},
};

/// The intersection of two solids.
pub struct Intersection<A, B> {
    first: A,
    second: B,
}

impl<A, B> Intersection<A, B> {
    pub fn new(first: A, second: B) -> Self {
        Self { first, second }
    }
}

impl<A: SolidOracle, B: SolidOracle> SolidOracle for Intersection<A, B> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.first
            .signed_distance(point)
            .max(self.second.signed_distance(point))
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.first.inside(point) && self.second.inside(point)
    }
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        if self.second.signed_distance(point) > self.first.signed_distance(point) {
            self.second.curvature(point)
        } else {
            self.first.curvature(point)
        }
    }
}

impl<A: SolidOracle, B: SolidOracle> SurfaceOracle for Intersection<A, B> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        let zero = Quantity::default();
        nearest_surviving(
            point,
            [
                self.first.project(point).map(|projection| {
                    let survives = self.second.signed_distance(&projection.point) <= zero;
                    (projection, survives)
                }),
                self.second.project(point).map(|projection| {
                    let survives = self.first.signed_distance(&projection.point) <= zero;
                    (projection, survives)
                }),
            ],
        )
    }
}

impl<A: ToHalfSpaces, B: ToHalfSpaces> ToHalfSpaces for Intersection<A, B> {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        Ok(HalfSpaces::Intersection(vec![
            self.first.to_half_spaces()?,
            self.second.to_half_spaces()?,
        ]))
    }
}
