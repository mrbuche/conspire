#[cfg(test)]
mod test;

use crate::geometry::csg::{HalfSpaces, Surface, ToHalfSpaces};
use crate::{
    geometry::{
        Coordinate, Direction,
        oracle::{Projection, SolidOracle, SurfaceOracle, ToSurfaceOracle},
    },
    math::{Quantity, Tensor},
    units::{Length, ReciprocalLength},
};

/// A ball.
pub struct Sphere {
    center: Coordinate<3>,
    radius: Quantity<Length>,
}

impl Sphere {
    /// The ball of `radius` about `center`; `radius` must be positive.
    pub fn new(center: Coordinate<3>, radius: Quantity<Length>) -> Result<Self, &'static str> {
        if radius <= Quantity::default() {
            return Err("sphere radius must be positive");
        }
        Ok(Self { center, radius })
    }
}

impl SolidOracle for Sphere {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        (point - &self.center).norm() - self.radius
    }
    fn curvature(&self, _point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        Some(1.0 / self.radius)
    }
}

impl SurfaceOracle for Sphere {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        let offset = point - &self.center;
        let normal = if offset.norm() > Quantity::default() {
            offset.normalized()
        } else {
            Direction::const_from([1.0, 0.0, 0.0])
        };
        Some(Projection {
            point: &self.center + &(&normal * self.radius),
            normal,
            exact: true,
        })
    }
}

impl ToSurfaceOracle for Sphere {
    fn to_surface_oracle(&self) -> impl SurfaceOracle + Sync + '_ {
        self
    }
}

impl ToHalfSpaces for Sphere {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        Ok(HalfSpaces::Inside(Surface::Sphere {
            center: self.center.clone(),
            radius: self.radius,
        }))
    }
}
