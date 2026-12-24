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

/// The union of two solids.
pub struct Union<A, B> {
    first: A,
    second: B,
}

impl<A, B> Union<A, B> {
    pub fn new(first: A, second: B) -> Self {
        Self { first, second }
    }
}

impl<A: SolidOracle, B: SolidOracle> SolidOracle for Union<A, B> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.first
            .signed_distance(point)
            .min(self.second.signed_distance(point))
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.first.inside(point) || self.second.inside(point)
    }
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        if self.second.signed_distance(point) < self.first.signed_distance(point) {
            self.second.curvature(point)
        } else {
            self.first.curvature(point)
        }
    }
}

impl<A: SolidOracle, B: SolidOracle> SurfaceOracle for Union<A, B> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        let zero = Quantity::default();
        nearest_surviving(
            point,
            [
                self.first.project(point).map(|projection| {
                    let survives = self.second.signed_distance(&projection.point) >= zero;
                    (projection, survives)
                }),
                self.second.project(point).map(|projection| {
                    let survives = self.first.signed_distance(&projection.point) >= zero;
                    (projection, survives)
                }),
            ],
        )
    }
}

impl<A: ToHalfSpaces, B: ToHalfSpaces> ToHalfSpaces for Union<A, B> {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        Ok(HalfSpaces::Union(vec![
            self.first.to_half_spaces()?,
            self.second.to_half_spaces()?,
        ]))
    }
}
