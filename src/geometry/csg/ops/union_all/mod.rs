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

/// The union of a collection of same-typed solids.
pub struct UnionAll<S>(Vec<S>);

impl<S> UnionAll<S> {
    pub fn new(solids: Vec<S>) -> Self {
        Self(solids)
    }
}

impl<S: SolidOracle> SolidOracle for UnionAll<S> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.0
            .iter()
            .map(|solid| solid.signed_distance(point))
            .fold(Quantity::new(f64::INFINITY), Quantity::min)
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.0.iter().any(|solid| solid.inside(point))
    }
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        self.0
            .iter()
            .map(|solid| (solid.signed_distance(point), solid))
            .fold(
                None,
                |nearest: Option<(Quantity<Length>, &S)>, (distance, solid)| match nearest {
                    Some((closest, _)) if closest <= distance => nearest,
                    _ => Some((distance, solid)),
                },
            )
            .and_then(|(_, solid)| solid.curvature(point))
    }
}

impl<S: SolidOracle> SurfaceOracle for UnionAll<S> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        let zero = Quantity::default();
        nearest_surviving(
            point,
            self.0.iter().enumerate().map(|(index, solid)| {
                solid.project(point).map(|projection| {
                    let survives = self.0.iter().enumerate().all(|(other, solid)| {
                        other == index || solid.signed_distance(&projection.point) >= zero
                    });
                    (projection, survives)
                })
            }),
        )
    }
}

impl<S: ToHalfSpaces> ToHalfSpaces for UnionAll<S> {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        self.0
            .iter()
            .map(S::to_half_spaces)
            .collect::<Result<_, _>>()
            .map(HalfSpaces::Union)
    }
}
