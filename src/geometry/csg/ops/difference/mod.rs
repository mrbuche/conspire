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

/// The difference of two solids.
pub struct Difference<A, B> {
    outer: A,
    inner: B,
}

impl<A, B> Difference<A, B> {
    pub fn new(outer: A, inner: B) -> Self {
        Self { outer, inner }
    }
}

impl<A: SolidOracle, B: SolidOracle> SolidOracle for Difference<A, B> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.outer
            .signed_distance(point)
            .max(-self.inner.signed_distance(point))
    }
    /// A point on the surface of the inner solid is inside, as it is not inside the inner solid.
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.outer.inside(point) && !self.inner.inside(point)
    }
    /// The curvature of the solid whose surface the point is on, which is the same for a hollow
    /// cut out of the outer solid, as the largest of the absolute principal curvatures.
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        if -self.inner.signed_distance(point) > self.outer.signed_distance(point) {
            self.inner.curvature(point)
        } else {
            self.outer.curvature(point)
        }
    }
}

impl<A: SolidOracle, B: SolidOracle> SurfaceOracle for Difference<A, B> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        let zero = Quantity::default();
        nearest_surviving(
            point,
            [
                self.outer.project(point).map(|projection| {
                    let survives = self.inner.signed_distance(&projection.point) >= zero;
                    (projection, survives)
                }),
                self.inner.project(point).map(|projection| {
                    let survives = self.outer.signed_distance(&projection.point) <= zero;
                    let normal = -projection.normal.clone();
                    (
                        Projection {
                            normal,
                            ..projection
                        },
                        survives,
                    )
                }),
            ],
        )
    }
}

impl<A: ToHalfSpaces, B: ToHalfSpaces> ToHalfSpaces for Difference<A, B> {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        Ok(HalfSpaces::Intersection(vec![
            self.outer.to_half_spaces()?,
            self.inner.to_half_spaces()?.complement(),
        ]))
    }
}
