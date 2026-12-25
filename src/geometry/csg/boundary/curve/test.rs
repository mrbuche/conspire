use super::{Curve, Loop};
use crate::{
    geometry::{Coordinate, Direction, csg::Surface, predicates::test::Lcg},
    math::{Quantity, Tensor, TensorArray},
    units::{Angle, Length},
};
use core::{array::from_fn, f64::consts::TAU};

const TOLERANCE: Quantity<Length> = Quantity::new(1.0e-9);

fn sphere(center: [f64; 3], radius: f64) -> Surface {
    Surface::Sphere {
        center: Coordinate::from(center),
        radius: Quantity::new(radius),
    }
}

fn cylinder(point: [f64; 3], axis: [f64; 3], radius: f64) -> Surface {
    Surface::Cylinder {
        point: Coordinate::from(point),
        axis: Coordinate::from(axis).normalized(),
        radius: Quantity::new(radius),
    }
}

fn plane(point: [f64; 3], normal: [f64; 3]) -> Surface {
    Surface::Plane {
        point: Coordinate::from(point),
        normal: Coordinate::from(normal).normalized(),
    }
}

fn samples(curve: &Curve, count: usize) -> Vec<Coordinate<3>> {
    (0..count)
        .map(|index| {
            let fraction = index as f64 / count as f64;
            match curve {
                Curve::Line(line) => line.point(Quantity::new(4.0 * fraction - 2.0)),
                Curve::Loop(closed) => closed.point(Angle::radians(TAU * fraction)),
            }
        })
        .collect()
}

fn gap(curve: &Curve, point: &Coordinate<3>) -> Quantity<Length> {
    let at = |parameter: f64| match curve {
        Curve::Line(line) => line.point(Quantity::new(parameter)),
        Curve::Loop(closed) => closed.point(Angle::radians(parameter)),
    };
    let (mut low, mut high) = match curve {
        Curve::Line(_) => (-4.0, 4.0),
        Curve::Loop(_) => (0.0, TAU),
    };
    let mut nearest = Quantity::new(f64::INFINITY);
    for count in [4000, 100, 100, 100] {
        let step = (high - low) / count as f64;
        let mut best = low;
        (0..=count).for_each(|index| {
            let parameter = low + step * index as f64;
            let distance = (at(parameter) - point).norm();
            if distance < nearest {
                (nearest, best) = (distance, parameter);
            }
        });
        (low, high) = (best - step, best + step);
    }
    nearest
}

fn curves(first: &Surface, second: &Surface) -> Vec<Curve> {
    let found = first.intersection(second, TOLERANCE);
    found
        .iter()
        .flat_map(|curve| samples(curve, 64))
        .for_each(|point| {
            [first, second].into_iter().for_each(|surface| {
                let off = surface.distance(&point).abs();
                assert!(off < TOLERANCE, "{off:?} off at {point:?}")
            })
        });
    found
}

#[test]
fn planes_cross_in_lines() {
    let first = plane([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    assert_eq!(
        curves(&first, &plane([2.0, 0.0, 0.0], [1.0, 0.2, 0.3])).len(),
        1
    );
    assert!(curves(&first, &plane([0.0, 0.0, 2.0], [0.0, 0.0, -1.0])).is_empty());
}

#[test]
fn a_sphere_crosses_planes_and_spheres_in_circles() {
    let ball = sphere([0.1, 0.2, 0.3], 1.0);
    assert_eq!(
        curves(&ball, &plane([0.0, 0.0, 0.5], [0.3, 0.1, 1.0])).len(),
        1
    );
    assert!(curves(&ball, &plane([0.0, 0.0, 1.3], [0.0, 0.0, 1.0])).is_empty());
    assert_eq!(curves(&ball, &sphere([1.0, 0.5, 0.3], 0.7)).len(), 1);
    assert!(curves(&ball, &sphere([0.1, 0.2, 0.3], 0.7)).is_empty());
    assert!(curves(&ball, &sphere([2.1, 0.2, 0.3], 1.0)).is_empty());
}

#[test]
fn a_plane_crosses_a_cylinder_in_lines_or_an_ellipse() {
    let pipe = cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5);
    assert_eq!(
        curves(&pipe, &plane([0.2, 0.0, 0.0], [1.0, 0.0, 0.0])).len(),
        2
    );
    assert_eq!(
        curves(&pipe, &plane([0.5, 0.0, 0.0], [1.0, 0.0, 0.0])).len(),
        1
    );
    assert!(curves(&pipe, &plane([0.7, 0.0, 0.0], [1.0, 0.0, 0.0])).is_empty());
    assert_eq!(
        curves(&pipe, &plane([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])).len(),
        1
    );
    assert_eq!(
        curves(&pipe, &plane([0.0, 0.0, 1.0], [0.4, -0.3, 0.5])).len(),
        1
    );
}

#[test]
fn a_sphere_crosses_a_cylinder_in_one_loop_or_two() {
    let pipe = cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5);
    assert_eq!(curves(&pipe, &sphere([0.0, 0.0, 0.3], 0.8)).len(), 2);
    assert!(curves(&pipe, &sphere([0.0, 0.0, 0.3], 0.3)).is_empty());
    assert_eq!(curves(&pipe, &sphere([0.1, 0.0, 0.3], 0.8)).len(), 2);
    assert_eq!(curves(&pipe, &sphere([0.4, 0.2, 0.3], 0.5)).len(), 1);
    assert!(curves(&pipe, &sphere([1.5, 0.0, 0.0], 0.5)).is_empty());
    assert_eq!(curves(&pipe, &sphere([0.25, 0.0, 0.0], 0.75)).len(), 2);
}

#[test]
fn parallel_cylinders_cross_in_lines() {
    let pipe = cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5);
    let other = |along: f64, radius| cylinder([along, 0.0, 3.0], [0.0, 0.0, -1.0], radius);
    assert_eq!(curves(&pipe, &other(0.6, 0.3)).len(), 2);
    assert_eq!(curves(&pipe, &other(0.8, 0.3)).len(), 1);
    assert!(curves(&pipe, &other(0.9, 0.3)).is_empty());
    assert!(curves(&pipe, &other(0.0, 0.3)).is_empty());
}

#[test]
fn skew_cylinders_cross_in_saddles() {
    let pipe = cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5);
    let other = |gap: f64, radius| cylinder([0.0, gap, 0.2], [1.0, 0.0, 0.3], radius);
    assert_eq!(curves(&pipe, &other(0.0, 0.3)).len(), 2);
    assert_eq!(curves(&pipe, &other(0.0, 0.7)).len(), 2);
    assert_eq!(curves(&pipe, &other(0.4, 0.3)).len(), 1);
    assert!(curves(&pipe, &other(0.9, 0.3)).is_empty());
    assert_eq!(curves(&pipe, &other(0.1, 0.3)).len(), 2);
    assert_eq!(curves(&pipe, &other(0.2, 0.3)).len(), 1);
    assert_eq!(curves(&pipe, &other(1.0e-12, 0.5 + 1.0e-7)).len(), 2);
}

#[test]
fn equal_cylinders_whose_axes_meet_cross_in_two_ellipses() {
    let found = curves(
        &cylinder([0.1, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5),
        &cylinder([0.1, 0.0, 0.4], [1.0, 0.0, 1.0], 0.5),
    );
    assert_eq!(found.len(), 2);
    assert!(
        found
            .iter()
            .all(|curve| matches!(curve, Curve::Loop(Loop::Ellipse { .. })))
    );
}

fn gradient(surface: &Surface, point: &Coordinate<3>) -> Direction<3> {
    let step = Quantity::new(1.0e-7);
    let mut gradient = Direction::zero();
    (0..3).for_each(|axis| {
        let mut away = point.clone();
        away[axis] += step;
        gradient[axis] = (surface.distance(&away) - surface.distance(point)) / step;
    });
    gradient.normalized()
}

fn on_both(first: &Surface, second: &Surface, mut point: Coordinate<3>) -> Option<Coordinate<3>> {
    for _ in 0..200 {
        for surface in [first, second] {
            let distance = surface.distance(&point);
            point -= gradient(surface, &point) * distance;
        }
    }
    [first, second]
        .iter()
        .all(|surface| surface.distance(&point).abs() < TOLERANCE)
        .then_some(point)
}

#[test]
fn no_curve_of_two_surfaces_is_missed() {
    let mut random = Lcg(1);
    let mut triple = |scale: f64| from_fn(|_| scale * (2.0 * random.unit() - 1.0));
    let mut missed = 0;
    let mut checked = 0;
    (0..300).for_each(|trial| {
        let radius = |v: [f64; 3]| 0.4 + v[0].abs();
        let pair = [0, 1].map(|which| {
            let (at, along, size) = (triple(0.4), triple(1.0), radius(triple(0.5)));
            match (trial + which * (trial / 3)) % 3 {
                0 => plane(at, along),
                1 => sphere(at, size),
                _ => cylinder(at, along, size),
            }
        });
        let found = curves(&pair[0], &pair[1]);
        (0..8).for_each(|_| {
            let seed = triple(1.0).into();
            if let Some(point) = on_both(&pair[0], &pair[1], seed)
                && point.norm() < Quantity::new(1.5)
            {
                checked += 1;
                if !found
                    .iter()
                    .any(|curve| gap(curve, &point) < Quantity::new(1.0e-3))
                {
                    missed += 1;
                }
            }
        });
    });
    assert!(checked > 1000, "only {checked} checked");
    assert_eq!(missed, 0, "of {checked}");
}
