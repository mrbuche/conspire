use super::TOLERANCE;
use crate::{
    geometry::{Coordinate, Direction},
    math::{Quantity, Tensor},
    units::Length,
};

/// A surface without edges, which parts space into an inside and an outside.
pub enum Surface {
    /// The plane through a point, inside which is against the normal.
    Plane {
        point: Coordinate<3>,
        normal: Direction<3>,
    },
    /// A sphere.
    Sphere {
        center: Coordinate<3>,
        radius: Quantity<Length>,
    },
    /// The unbounded circular cylinder about the line through a point along an axis.
    Cylinder {
        point: Coordinate<3>,
        axis: Direction<3>,
        radius: Quantity<Length>,
    },
}

impl Surface {
    /// The signed distance from the surface to the point, negative inside.
    pub(super) fn distance(&self, to: &Coordinate<3>) -> Quantity<Length> {
        match self {
            Self::Plane { point, normal } => (to - point) * normal,
            Self::Sphere { center, radius } => (to - center).norm() - radius,
            Self::Cylinder {
                point,
                axis,
                radius,
            } => across(to, point, axis) - *radius,
        }
    }
    /// The size of what the surface is measured with, which its tolerance is a fraction of.
    pub(super) fn size(&self) -> Quantity<Length> {
        match self {
            Self::Plane { point, .. } => point.norm(),
            Self::Sphere { center, radius } => center.norm() + radius,
            Self::Cylinder { point, radius, .. } => point.norm() + radius,
        }
    }
    /// Whether another surface is this one, and if so whether its inside is the outside of this.
    pub(super) fn coincides(&self, other: &Self, tolerance: Quantity<Length>) -> Option<bool> {
        let parallel = |a: &Direction<3>, b: &Direction<3>| {
            let cosine = (a * b).value();
            (cosine.abs() > 1.0 - TOLERANCE).then_some(cosine < 0.0)
        };
        match (self, other) {
            (
                Self::Plane { normal, .. },
                Self::Plane {
                    point: other_point,
                    normal: other_normal,
                },
            ) => parallel(normal, other_normal)
                .filter(|_| self.distance(other_point).abs() <= tolerance),
            (
                Self::Sphere { center, radius },
                Self::Sphere {
                    center: other_center,
                    radius: other_radius,
                },
            ) => ((other_center - center).norm() <= tolerance
                && (other_radius - radius).abs() <= tolerance)
                .then_some(false),
            (
                Self::Cylinder {
                    point,
                    axis,
                    radius,
                },
                Self::Cylinder {
                    point: other_point,
                    axis: other_axis,
                    radius: other_radius,
                },
            ) => (parallel(axis, other_axis).is_some()
                && across(other_point, point, axis) <= tolerance
                && (other_radius - radius).abs() <= tolerance)
                .then_some(false),
            _ => None,
        }
    }
}

/// The distance of a point from the line through another along an axis.
fn across(to: &Coordinate<3>, point: &Coordinate<3>, axis: &Direction<3>) -> Quantity<Length> {
    let offset = to - point;
    (&offset - &(axis * (&offset * axis))).norm()
}
