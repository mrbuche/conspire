use super::{TOLERANCE, curve::frame};
use crate::{
    geometry::{Coordinate, Direction, csg::axis::across},
    math::{CrossProduct, Quantity, Tensor},
    units::{Length, ReciprocalLength},
};

/// A surface without edges, which parts space into an inside and an outside.
#[derive(Clone)]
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
    /// The surface moved by the offset.
    pub(super) fn moved(&self, offset: &Coordinate<3>) -> Self {
        let mut moved = self.clone();
        match &mut moved {
            Self::Plane { point, .. } | Self::Cylinder { point, .. } => *point += offset,
            Self::Sphere { center, .. } => *center += offset,
        }
        moved
    }
    /// The surface with its direction of unit length, if it is one.
    pub(super) fn checked(self) -> Result<Self, &'static str> {
        let at = |point: &Coordinate<3>| {
            point
                .norm()
                .value()
                .is_finite()
                .then_some(())
                .ok_or("a surface must be at a finite place")
        };
        let along = |direction: Direction<3>| {
            let length = direction.norm().value();
            (length.is_finite() && length > TOLERANCE)
                .then(|| direction.normalized())
                .ok_or("a surface must have a direction")
        };
        let wide = |radius: Quantity<Length>| {
            (radius.value().is_finite() && radius > Quantity::default())
                .then_some(radius)
                .ok_or("a surface must have a positive radius")
        };
        Ok(match self {
            Self::Plane { point, normal } => {
                at(&point)?;
                let normal = along(normal)?;
                Self::Plane { point, normal }
            }
            Self::Sphere { center, radius } => {
                at(&center)?;
                let radius = wide(radius)?;
                Self::Sphere { center, radius }
            }
            Self::Cylinder {
                point,
                axis,
                radius,
            } => {
                at(&point)?;
                let (axis, radius) = (along(axis)?, wide(radius)?);
                Self::Cylinder {
                    point,
                    axis,
                    radius,
                }
            }
        })
    }
    /// The signed distance from the surface to the point, negative inside.
    pub(super) fn distance(&self, to: &Coordinate<3>) -> Quantity<Length> {
        match self {
            Self::Plane { point, normal } => (to - point) * normal,
            Self::Sphere { center, radius } => (to - center).norm() - radius,
            Self::Cylinder {
                point,
                axis,
                radius,
            } => across(&(to - point), axis).norm() - *radius,
        }
    }
    /// The unit normal of the surface through the point, out of its inside.
    pub(super) fn normal(&self, point: &Coordinate<3>) -> Direction<3> {
        match self {
            Self::Plane { normal, .. } => normal.clone(),
            Self::Sphere { center, .. } => (point - center).normalized(),
            Self::Cylinder {
                point: base, axis, ..
            } => across(&(point - base), axis).normalized(),
        }
    }
    /// The sine of the angle at which this surface and another cross at the point.
    pub(super) fn sine(&self, other: &Self, point: &Coordinate<3>) -> Quantity {
        self.normal(point).cross(&other.normal(point)).norm()
    }
    /// The greatest curvature of the surface, which is the same everywhere on it.
    pub(super) fn curvature(&self) -> Quantity<ReciprocalLength> {
        match self {
            Self::Plane { .. } => Quantity::default(),
            Self::Sphere { radius, .. } | Self::Cylinder { radius, .. } => 1.0 / *radius,
        }
    }
    /// The nearest point of the whole surface, or one of them where there are many.
    pub(super) fn foot(&self, point: &Coordinate<3>, tolerance: Quantity<Length>) -> Coordinate<3> {
        match self {
            Self::Plane { normal, .. } => point - normal * self.distance(point),
            Self::Sphere { center, radius } => {
                let offset = point - center;
                let toward = if offset.norm() > tolerance {
                    offset.normalized()
                } else {
                    Direction::const_from([1.0, 0.0, 0.0])
                };
                center + toward * radius
            }
            Self::Cylinder {
                point: base,
                axis,
                radius,
            } => {
                let offset = point - base;
                let on_axis = base + axis * (offset * axis);
                let across = point - &on_axis;
                let toward = if across.norm() > tolerance {
                    across.normalized()
                } else {
                    let [first, _] = frame(axis);
                    first
                };
                on_axis + toward * radius
            }
        }
    }
    /// A point that places the surface, and how far about it the surface is measured with.
    pub(super) fn anchor(&self) -> (&Coordinate<3>, Quantity<Length>) {
        match self {
            Self::Plane { point, .. } => (point, Quantity::default()),
            Self::Sphere { center, radius } => (center, *radius),
            Self::Cylinder { point, radius, .. } => (point, *radius),
        }
    }
    /// Whether another surface is this one, and if so whether its inside is the outside of this.
    pub(super) fn coincides(&self, other: &Self, tolerance: Quantity<Length>) -> Option<bool> {
        let parallel = |a: &Direction<3>, b: &Direction<3>| {
            (a.cross(b).norm().value() <= TOLERANCE).then_some((a * b).value() < 0.0)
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
                && across(&(other_point - point), axis).norm() <= tolerance
                && (other_radius - radius).abs() <= tolerance)
                .then_some(false),
            _ => None,
        }
    }
}
