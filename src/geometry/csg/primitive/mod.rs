//! A closed enum over the analytic primitives, so a single [`Union`](super::ops::Union) or
//! [`Partition`](crate::geometry::oracle::Partition) can mix shapes without trait objects.

#[cfg(test)]
mod test;

use super::{Cone, Cuboid, Cylinder, Ellipsoid, Sphere, Torus};
use crate::geometry::csg::{HalfSpaces, ToHalfSpaces};
use crate::{
    geometry::{
        Coordinate,
        oracle::{Projection, SolidOracle, SurfaceOracle, ToSurfaceOracle},
    },
    math::Quantity,
    units::{Length, ReciprocalLength},
};

/// Any one analytic primitive.
pub enum Primitive {
    Cone(Cone),
    Cuboid(Cuboid),
    Cylinder(Cylinder),
    Ellipsoid(Ellipsoid),
    Sphere(Sphere),
    Torus(Torus),
}

impl From<Cone> for Primitive {
    fn from(primitive: Cone) -> Self {
        Self::Cone(primitive)
    }
}

impl From<Cuboid> for Primitive {
    fn from(primitive: Cuboid) -> Self {
        Self::Cuboid(primitive)
    }
}

impl From<Cylinder> for Primitive {
    fn from(primitive: Cylinder) -> Self {
        Self::Cylinder(primitive)
    }
}

impl From<Ellipsoid> for Primitive {
    fn from(primitive: Ellipsoid) -> Self {
        Self::Ellipsoid(primitive)
    }
}

impl From<Sphere> for Primitive {
    fn from(primitive: Sphere) -> Self {
        Self::Sphere(primitive)
    }
}

impl From<Torus> for Primitive {
    fn from(primitive: Torus) -> Self {
        Self::Torus(primitive)
    }
}

impl SolidOracle for Primitive {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        match self {
            Self::Cone(primitive) => primitive.signed_distance(point),
            Self::Cuboid(primitive) => primitive.signed_distance(point),
            Self::Cylinder(primitive) => primitive.signed_distance(point),
            Self::Ellipsoid(primitive) => primitive.signed_distance(point),
            Self::Sphere(primitive) => primitive.signed_distance(point),
            Self::Torus(primitive) => primitive.signed_distance(point),
        }
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        match self {
            Self::Cone(primitive) => primitive.inside(point),
            Self::Cuboid(primitive) => primitive.inside(point),
            Self::Cylinder(primitive) => primitive.inside(point),
            Self::Ellipsoid(primitive) => primitive.inside(point),
            Self::Sphere(primitive) => primitive.inside(point),
            Self::Torus(primitive) => primitive.inside(point),
        }
    }
    fn crossing(
        &self,
        inside: &Coordinate<3>,
        outside: &Coordinate<3>,
        resolution: Quantity<Length>,
    ) -> Coordinate<3> {
        match self {
            Self::Cone(primitive) => primitive.crossing(inside, outside, resolution),
            Self::Cuboid(primitive) => primitive.crossing(inside, outside, resolution),
            Self::Cylinder(primitive) => primitive.crossing(inside, outside, resolution),
            Self::Ellipsoid(primitive) => primitive.crossing(inside, outside, resolution),
            Self::Sphere(primitive) => primitive.crossing(inside, outside, resolution),
            Self::Torus(primitive) => primitive.crossing(inside, outside, resolution),
        }
    }
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        match self {
            Self::Cone(primitive) => primitive.curvature(point),
            Self::Cuboid(primitive) => primitive.curvature(point),
            Self::Cylinder(primitive) => primitive.curvature(point),
            Self::Ellipsoid(primitive) => primitive.curvature(point),
            Self::Sphere(primitive) => primitive.curvature(point),
            Self::Torus(primitive) => primitive.curvature(point),
        }
    }
}

impl SurfaceOracle for Primitive {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        match self {
            Self::Cone(primitive) => primitive.project(point),
            Self::Cuboid(primitive) => primitive.project(point),
            Self::Cylinder(primitive) => primitive.project(point),
            Self::Ellipsoid(primitive) => primitive.project(point),
            Self::Sphere(primitive) => primitive.project(point),
            Self::Torus(primitive) => primitive.project(point),
        }
    }
}

impl ToSurfaceOracle for Primitive {
    fn to_surface_oracle(&self) -> impl SurfaceOracle + Sync + '_ {
        self
    }
}

impl ToHalfSpaces for Primitive {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        match self {
            Self::Cuboid(primitive) => primitive.to_half_spaces(),
            Self::Cylinder(primitive) => primitive.to_half_spaces(),
            Self::Sphere(primitive) => primitive.to_half_spaces(),
            Self::Cone(_) | Self::Ellipsoid(_) | Self::Torus(_) => Err(
                "a cone, ellipsoid or torus is not yet booleans of planes, spheres and cylinders",
            ),
        }
    }
}
