//! A solid that is an analytic primitive, a closed surface, or the union of solids that are, so
//! that a single [`Partition`](crate::geometry::oracle::Partition) can mix them without trait
//! objects.

#[cfg(test)]
mod test;

use super::{Primitive, ops::UnionAll};
use crate::geometry::csg::{HalfSpaces, ToHalfSpaces};
use crate::{
    geometry::{
        Coordinate,
        mesh::Watertight,
        oracle::{Projection, SolidOracle, SurfaceOracle, ToSurfaceOracle},
    },
    math::Quantity,
    units::{Length, ReciprocalLength},
};

/// A solid known through its signed distance.
pub enum Volume {
    /// An analytic primitive.
    Primitive(Primitive),
    /// The inside of a closed triangulated surface.
    Surface(Box<Watertight>),
    /// Solids that make one, which may themselves be any of these.
    Union(UnionAll<Volume>),
}

impl Volume {
    /// The union of the solids, as one solid.
    pub fn union(volumes: Vec<Volume>) -> Self {
        Self::Union(UnionAll::new(volumes))
    }
}

impl<P: Into<Primitive>> From<P> for Volume {
    fn from(primitive: P) -> Self {
        Self::Primitive(primitive.into())
    }
}

impl From<Watertight> for Volume {
    fn from(surface: Watertight) -> Self {
        Self::Surface(Box::new(surface))
    }
}

impl SolidOracle for Volume {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        match self {
            Self::Primitive(solid) => solid.signed_distance(point),
            Self::Surface(solid) => solid.signed_distance(point),
            Self::Union(solid) => solid.signed_distance(point),
        }
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        match self {
            Self::Primitive(solid) => solid.inside(point),
            Self::Surface(solid) => solid.inside(point),
            Self::Union(solid) => solid.inside(point),
        }
    }
    fn crossing(
        &self,
        inside: &Coordinate<3>,
        outside: &Coordinate<3>,
        resolution: Quantity<Length>,
    ) -> Coordinate<3> {
        match self {
            Self::Primitive(solid) => solid.crossing(inside, outside, resolution),
            Self::Surface(solid) => solid.crossing(inside, outside, resolution),
            Self::Union(solid) => solid.crossing(inside, outside, resolution),
        }
    }
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        match self {
            Self::Primitive(solid) => solid.curvature(point),
            Self::Surface(solid) => solid.curvature(point),
            Self::Union(solid) => solid.curvature(point),
        }
    }
}

impl SurfaceOracle for Volume {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        match self {
            Self::Primitive(solid) => solid.project(point),
            Self::Surface(solid) => solid.project(point),
            Self::Union(solid) => solid.project(point),
        }
    }
}

impl ToSurfaceOracle for Volume {
    fn to_surface_oracle(&self) -> impl SurfaceOracle + Sync + '_ {
        self
    }
}

impl ToHalfSpaces for Volume {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        match self {
            Self::Primitive(solid) => solid.to_half_spaces(),
            Self::Surface(_) => Err("a triangulated surface is not booleans of exact surfaces"),
            Self::Union(solid) => solid.to_half_spaces(),
        }
    }
}
