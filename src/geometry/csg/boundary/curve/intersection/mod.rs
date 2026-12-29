use super::{
    Curve, Loop, circle, line,
    saddle::{Cylindrical, Other, saddles},
};
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{
            axis::across,
            boundary::{Surface, TOLERANCE},
        },
    },
    math::{CrossProduct, Quantity, Scalar, Tensor},
    units::{Dimensionless, Length},
};

impl Surface {
    /// Where this surface crosses another that does not coincide with it, where lengths within
    /// the tolerance are taken as equal.
    ///
    /// Surfaces that only touch at a point have no curve there.
    pub(in crate::geometry::csg::boundary) fn intersection(
        &self,
        other: &Self,
        tolerance: Quantity<Length>,
    ) -> Vec<Curve> {
        match (self, other) {
            (
                Self::Plane { point, normal },
                Self::Plane {
                    point: other_point,
                    normal: other_normal,
                },
            ) => plane_plane(point, normal, other_point, other_normal),
            (Self::Plane { point, normal }, Self::Sphere { center, radius })
            | (Self::Sphere { center, radius }, Self::Plane { point, normal }) => {
                plane_sphere(point, normal, center, *radius, tolerance)
            }
            (
                Self::Plane { point, normal },
                Self::Cylinder {
                    point: base,
                    axis,
                    radius,
                },
            )
            | (
                Self::Cylinder {
                    point: base,
                    axis,
                    radius,
                },
                Self::Plane { point, normal },
            ) => plane_cylinder(point, normal, base, axis, *radius, tolerance),
            (
                Self::Sphere { center, radius },
                Self::Sphere {
                    center: other_center,
                    radius: other_radius,
                },
            ) => sphere_sphere(center, *radius, other_center, *other_radius, tolerance),
            (
                Self::Sphere { center, radius },
                Self::Cylinder {
                    point,
                    axis,
                    radius: other_radius,
                },
            )
            | (
                Self::Cylinder {
                    point,
                    axis,
                    radius: other_radius,
                },
                Self::Sphere { center, radius },
            ) => sphere_cylinder(center, *radius, point, axis, *other_radius, tolerance),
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
            ) => cylinder_cylinder(
                (point, axis, *radius),
                (other_point, other_axis, *other_radius),
                tolerance,
            ),
        }
    }
}

fn plane_plane(
    point: &Coordinate<3>,
    normal: &Direction<3>,
    other_point: &Coordinate<3>,
    other_normal: &Direction<3>,
) -> Vec<Curve> {
    let along = normal.cross(other_normal);
    if along.norm().value() <= TOLERANCE {
        return Vec::new();
    }
    let toward = along.cross(normal);
    let distance = (other_point - point) * other_normal;
    let sine_squared = &along * &along;
    vec![line(
        point + toward * (distance / sine_squared),
        along.normalized(),
    )]
}

fn plane_sphere(
    point: &Coordinate<3>,
    normal: &Direction<3>,
    center: &Coordinate<3>,
    radius: Quantity<Length>,
    tolerance: Quantity<Length>,
) -> Vec<Curve> {
    let distance = (center - point) * normal;
    if distance.abs() >= radius - tolerance {
        return Vec::new();
    }
    vec![circle(
        center - normal * distance,
        normal,
        (radius * radius - distance * distance).sqrt(),
    )]
}

fn plane_cylinder(
    point: &Coordinate<3>,
    normal: &Direction<3>,
    base: &Coordinate<3>,
    axis: &Direction<3>,
    radius: Quantity<Length>,
    tolerance: Quantity<Length>,
) -> Vec<Curve> {
    let cosine = normal * axis;
    let side = axis.cross(normal);
    if cosine.abs().value() <= TOLERANCE {
        let distance = (base - point) * normal;
        if distance.abs() > radius + tolerance {
            return Vec::new();
        }
        let foot = base - normal * distance;
        let half = (radius * radius - distance * distance)
            .max(Quantity::default())
            .sqrt();
        let side = side.normalized();
        return if radius - distance.abs() <= tolerance {
            vec![line(foot, axis.clone())]
        } else {
            [-1.0, 1.0]
                .map(|sign| line(&foot + &side * (half * sign), axis.clone()))
                .into()
        };
    }
    let center = base + axis * ((point - base) * normal / cosine);
    if side.norm().value() <= TOLERANCE {
        return vec![circle(center, normal, radius)];
    }
    let minor = side.normalized();
    let major = minor.cross(normal).normalized();
    vec![Curve::Loop(Loop::Ellipse {
        center,
        major: major * (radius / cosine.abs()),
        minor: minor * radius,
    })]
}

fn sphere_sphere(
    center: &Coordinate<3>,
    radius: Quantity<Length>,
    other_center: &Coordinate<3>,
    other_radius: Quantity<Length>,
    tolerance: Quantity<Length>,
) -> Vec<Curve> {
    let between = other_center - center;
    let distance = between.norm();
    if distance <= tolerance
        || distance >= radius + other_radius - tolerance
        || distance <= (radius - other_radius).abs() + tolerance
    {
        return Vec::new();
    }
    let along =
        (distance * distance + radius * radius - other_radius * other_radius) / (distance * 2.0);
    let normal = between.normalized();
    vec![circle(
        center + &normal * along,
        &normal,
        (radius * radius - along * along)
            .max(Quantity::default())
            .sqrt(),
    )]
}

fn sphere_cylinder(
    center: &Coordinate<3>,
    radius: Quantity<Length>,
    base: &Coordinate<3>,
    axis: &Direction<3>,
    cylinder_radius: Quantity<Length>,
    tolerance: Quantity<Length>,
) -> Vec<Curve> {
    let offset = center - base;
    let foot = base + axis * (offset * axis);
    let across = center - &foot;
    let distance = across.norm();
    if distance <= tolerance {
        let excess = radius - cylinder_radius;
        return if excess.abs() <= tolerance {
            vec![circle(foot, axis, cylinder_radius)]
        } else if radius < cylinder_radius {
            Vec::new()
        } else {
            let height = (radius * radius - cylinder_radius * cylinder_radius).sqrt();
            [-1.0, 1.0]
                .map(|sign| circle(&foot + axis * (height * sign), axis, cylinder_radius))
                .into()
        };
    }
    let first = across.normalized();
    let second = axis.cross(&first);
    let mut squared = radius * radius - cylinder_radius * cylinder_radius - distance * distance;
    let across_both = cylinder_radius * distance * 2.0;
    if (radius - (cylinder_radius + distance)).abs() <= tolerance {
        squared = across_both;
    } else if (radius - (cylinder_radius - distance).abs()).abs() <= tolerance {
        squared = across_both * -1.0;
    }
    let edge = squared / (cylinder_radius * distance * -2.0);
    saddles(
        Cylindrical {
            base: foot,
            axis: axis.clone(),
            across: [first, second],
            radius: cylinder_radius,
            other: Other::Sphere {
                squared,
                offset: distance,
            },
        },
        edge,
        Dimensionless::of(Scalar::INFINITY),
    )
}

type Cylinder<'a> = (&'a Coordinate<3>, &'a Direction<3>, Quantity<Length>);

fn cylinder_cylinder(
    (base, axis, radius): Cylinder,
    (other_base, other_axis, other_radius): Cylinder,
    tolerance: Quantity<Length>,
) -> Vec<Curve> {
    let normal = axis.cross(other_axis);
    if normal.norm().value() <= TOLERANCE {
        return parallel_cylinders(
            (base, axis, radius),
            (other_base, other_axis, other_radius),
            tolerance,
        );
    }
    let first = normal.normalized();
    let second = axis.cross(&first);
    let between = base - other_base;
    let mut gap = &between * &first;
    let cosine = axis * other_axis;
    let lean = axis - other_axis * cosine;
    let sine = lean.norm();
    if gap.abs() <= tolerance && (radius - other_radius).abs() <= tolerance {
        let along = -((&between - other_axis * (&between * other_axis)) * &lean) / (sine * sine);
        let meet = base + axis * along;
        return halving(axis, other_axis)
            .into_iter()
            .flat_map(|normal| plane_cylinder(&meet, &normal, base, axis, radius, tolerance))
            .collect();
    }
    let within = (radius - other_radius).abs();
    if (gap.abs() - within).abs() <= tolerance {
        gap = within * gap.value().signum();
    }
    saddles(
        Cylindrical {
            base: base.clone(),
            axis: axis.clone(),
            across: [first, second],
            radius,
            other: Other::Cylinder {
                radius: other_radius,
                gap,
                lean: lean.normalized(),
                sine,
                between,
            },
        },
        (-other_radius - gap) / radius,
        (other_radius - gap) / radius,
    )
}

/// The normals of the two planes that halve the angles between two axes that are not parallel.
fn halving(axis: &Direction<3>, other_axis: &Direction<3>) -> [Direction<3>; 2] {
    let (sum, difference) = (axis + other_axis, axis - other_axis);
    let (long, short) = if (axis * other_axis).value() < 0.0 {
        (difference, sum)
    } else {
        (sum, difference)
    };
    let long = long.normalized();
    let short = (&short - &long * (&short * &long)).normalized();
    [short, long]
}

fn parallel_cylinders(
    (base, axis, radius): Cylinder,
    (other_base, _, other_radius): Cylinder,
    tolerance: Quantity<Length>,
) -> Vec<Curve> {
    let apart = across(&(other_base - base), axis);
    let distance = apart.norm();
    if distance <= tolerance
        || distance > radius + other_radius + tolerance
        || distance < (radius - other_radius).abs() - tolerance
    {
        return Vec::new();
    }
    let toward = apart.normalized();
    let side = axis.cross(&toward);
    let along =
        (distance * distance + radius * radius - other_radius * other_radius) / (distance * 2.0);
    let foot = base + toward * along;
    let half = (radius * radius - along * along)
        .max(Quantity::default())
        .sqrt();
    if distance >= radius + other_radius - tolerance
        || distance <= (radius - other_radius).abs() + tolerance
    {
        vec![line(foot, axis.clone())]
    } else {
        [-1.0, 1.0]
            .map(|sign| line(&foot + &side * (half * sign), axis.clone()))
            .into()
    }
}
