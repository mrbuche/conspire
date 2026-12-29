use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{
            Boundary, Cuboid, Cylinder, HalfSpaces, Sphere, Surface, ToHalfSpaces,
            boundary::curve::frame,
            ops::{Difference, Intersection, Union, UnionAll},
            test::{assert_contract, assert_lipschitz},
        },
        oracle::{SolidOracle, SurfaceOracle},
        predicates::test::Lcg,
    },
    math::{Quantity, Scalar, Tensor, assert::AssertionError},
    units::Length,
};
use core::cell::RefCell;
use core::{array::from_fn, f64::consts::TAU};

const SPACING: Scalar = 0.03;

struct Made(RefCell<Option<HalfSpaces>>);

impl ToHalfSpaces for Made {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        self.0.borrow_mut().take().ok_or("already taken")
    }
}

fn cuboid(low: [f64; 3], high: [f64; 3]) -> Result<Cuboid, &'static str> {
    Cuboid::new(low.into(), high.into())
}

fn cylinder(
    base: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    height: f64,
) -> Result<Cylinder, &'static str> {
    Cylinder::new(
        base.into(),
        Direction::const_from(axis),
        Quantity::new(radius),
        Quantity::new(height),
    )
}

fn sphere(center: [f64; 3], radius: f64) -> Result<Sphere, &'static str> {
    Sphere::new(center.into(), Quantity::new(radius))
}

fn samples(boundary: &Boundary) -> Vec<Coordinate<3>> {
    let count = (4.0 / SPACING) as usize;
    let place = |i: usize| -2.0 + SPACING * i as Scalar;
    boundary
        .surfaces
        .iter()
        .flat_map(|surface| {
            (0..count).flat_map(move |i| {
                (0..count).map(move |j| {
                    let angle = TAU * i as Scalar / count as Scalar;
                    let around = |first: &Direction<3>, second: &Direction<3>| {
                        first * angle.cos() + second * angle.sin()
                    };
                    match surface {
                        Surface::Plane { normal, .. } => {
                            let most = (0..3)
                                .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
                                .unwrap_or(0);
                            let mut on = Coordinate::default();
                            on[(most + 1) % 3] = Quantity::new(place(i));
                            on[(most + 2) % 3] = Quantity::new(place(j));
                            let off = surface.distance(&on);
                            on[most] -= off / normal[most];
                            on
                        }
                        Surface::Sphere { center, radius } => {
                            let height = -1.0 + 2.0 * j as Scalar / count as Scalar;
                            let level = (1.0 - height * height).sqrt();
                            let unit = Direction::const_from([
                                level * angle.cos(),
                                level * angle.sin(),
                                height,
                            ]);
                            center + unit * radius
                        }
                        Surface::Cylinder {
                            point,
                            axis,
                            radius,
                        } => {
                            let [first, second] = frame(axis);
                            point
                                + axis * Quantity::<Length>::new(place(j))
                                + around(&first, &second) * radius
                        }
                    }
                })
            })
        })
        .filter(|point| match *boundary.through(point) {
            [index] => {
                let off = boundary.surfaces[index].normal(point) * Quantity::<Length>::new(1.0e-6);
                boundary.contains(&(point - &off)) != boundary.contains(&(point + off))
            }
            _ => false,
        })
        .collect()
}

fn assert_nearest(boundary: &Boundary, points: &[Coordinate<3>]) {
    let samples = samples(boundary);
    points.iter().for_each(|point| {
        let Some(projection) = boundary.project(point) else {
            assert!(samples.is_empty(), "no projection of {point:?}");
            return;
        };
        assert!(
            boundary.on_boundary(&projection.point),
            "{point:?} goes off the boundary to {:?}",
            projection.point
        );
        let distance = (&projection.point - point).norm();
        let nearest = samples
            .iter()
            .map(|sample| (sample - point).norm())
            .fold(Quantity::new(f64::INFINITY), Quantity::min);
        assert!(
            distance.value() < nearest.value() + 1.0e-7,
            "{point:?} is {distance:?} to {:?}, but {nearest:?} to a sample",
            projection.point
        );
        assert!((projection.normal.norm().value() - 1.0).abs() < 1.0e-9);
    });
}

fn points(random: &mut Lcg, count: usize) -> Vec<Coordinate<3>> {
    (0..count)
        .map(|_| from_fn(|_| 2.0 * random.unit() - 1.0).into())
        .collect()
}

#[test]
fn the_nearest_point_of_a_box_is_found() -> Result<(), &'static str> {
    let boundary = Boundary::new(&cuboid([0.0; 3], [1.0; 3])?)?;
    let check = |from: [f64; 3], to: [f64; 3], normal: [f64; 3]| {
        let projection = boundary.project(&from.into()).expect("a projection");
        assert!((projection.point - Coordinate::from(to)).norm().value() < 1.0e-9);
        assert!((projection.normal - Direction::from(normal)).norm().value() < 1.0e-9);
    };
    check([0.5, 0.5, 0.9], [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]);
    check([0.5, 0.5, 1.5], [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]);
    check([0.5, 0.5, 1.0], [0.5, 0.5, 1.0], [0.0, 0.0, 1.0]);
    let root = 0.5_f64.sqrt();
    check([1.3, 0.5, 1.3], [1.0, 0.5, 1.0], [root, 0.0, root]);
    check([1.0, 0.5, 1.0], [1.0, 0.5, 1.0], [root, 0.0, root]);
    Ok(())
}

#[test]
fn the_nearest_point_of_three_bores_is_found() -> Result<(), &'static str> {
    let bore = |axis: usize| {
        let mut base = [0.007, -0.004, 0.003];
        let mut direction = [0.0; 3];
        base[axis] -= 0.3;
        direction[axis] = 1.0;
        cylinder(base, direction, 0.11, 0.6)
    };
    let boundary = Boundary::new(&Difference::new(
        Intersection::new(cuboid([-0.22; 3], [0.22; 3])?, sphere([0.0; 3], 0.29)?),
        UnionAll::new(vec![bore(0)?, bore(1)?, bore(2)?]),
    ))?;
    let near = points(&mut Lcg(3), 400)
        .into_iter()
        .map(|point| point * 0.35)
        .collect::<Vec<_>>();
    assert_nearest(&boundary, &near);
    Ok(())
}

#[test]
fn the_nearest_point_of_random_solids_is_found() -> Result<(), &'static str> {
    for (grid, seed) in [(true, 7), (false, 11)] {
        let mut random = Lcg(seed);
        for trial in 0..36 {
            let mut pick = |low: f64, high: f64| {
                let value = low + (high - low) * random.unit();
                if grid {
                    (value * 4.0).round() / 4.0
                } else {
                    value
                }
            };
            let mut made = |kind: usize| -> Result<HalfSpaces, &'static str> {
                let at = [pick(-0.6, 0.6), pick(-0.6, 0.6), pick(-0.6, 0.6)];
                let size = pick(0.25, 0.8);
                match kind % 3 {
                    0 => cuboid(at, at.map(|x| x + size))?.to_half_spaces(),
                    1 => sphere(at, size)?.to_half_spaces(),
                    _ => {
                        let mut axis = [0.0; 3];
                        axis[pick(0.0, 2.0).round() as usize] = 1.0;
                        cylinder(at, axis, size, pick(0.5, 1.5))?.to_half_spaces()
                    }
                }
            };
            let (a, b, c) = (made(trial)?, made(trial / 3)?, made(trial / 9)?);
            let first = match trial % 4 {
                0 | 1 => HalfSpaces::Union(vec![a, b]),
                2 => HalfSpaces::Intersection(vec![a, b]),
                _ => HalfSpaces::Intersection(vec![a, b.complement()]),
            };
            let all = if trial % 2 == 0 {
                HalfSpaces::Union(vec![first, c])
            } else {
                HalfSpaces::Intersection(vec![first, c.complement()])
            };
            let boundary = Boundary::new(&Made(Some(all).into()))?;
            assert_nearest(&boundary, &points(&mut random, 40));
        }
    }
    Ok(())
}

#[test]
fn a_corner_of_narrow_faces_is_on_the_boundary() -> Result<(), &'static str> {
    let corner = [0.12368309746014206, 0.12551403446225506, 0.5131401873070128];
    let boundary = Boundary::new(&Intersection::new(
        cuboid([corner[0], -1.0, corner[2]], [1.5; 3])?,
        sphere(
            [
                -0.16961468245607997,
                0.030689536841882137,
                -0.13753843205846544,
            ],
            0.7199985685764283,
        )?,
    ))?;
    let on_sphere = |y: f64| {
        let [x, z] = [
            corner[0] + 0.16961468245607997,
            corner[2] + 0.13753843205846544,
        ];
        0.030689536841882137
            + (0.7199985685764283_f64.powi(2) - x * x - z * z)
                .sqrt()
                .copysign(y)
    };
    let point = [corner[0], on_sphere(1.0), corner[2]];
    assert!((point[1] - corner[1]).abs() < 1.0e-9);
    assert!(boundary.on_boundary(&point.into()));
    Ok(())
}

#[test]
fn faces_at_a_slight_angle_are_not_merged() -> Result<(), &'static str> {
    let angle: Scalar = 4.0e-5;
    let below = |normal: [f64; 3]| {
        HalfSpaces::Inside(Surface::Plane {
            point: [0.0; 3].into(),
            normal: Coordinate::from(normal).normalized(),
        })
    };
    let boundary = Boundary::new(&Made(
        Some(HalfSpaces::Intersection(vec![
            cuboid([-1.0; 3], [1.0; 3])?.to_half_spaces()?,
            HalfSpaces::Union(vec![
                below([0.0, 0.0, 1.0]),
                below([-angle.sin(), 0.0, angle.cos()]),
            ]),
        ]))
        .into(),
    ))?;
    let top = boundary
        .project(&[0.9, 0.0, 0.5].into())
        .expect("a projection")
        .point;
    assert!((top[2].value() - top[0].value() * angle.tan()).abs() < 1.0e-9);
    assert!(top[2].value() > 3.0e-5);
    Ok(())
}

#[test]
fn a_solid_far_from_the_origin_has_the_same_boundary() -> Result<(), &'static str> {
    let distances = |shift: Scalar| -> Result<Vec<Scalar>, &'static str> {
        let moved = |point: [f64; 3]| point.map(|x| x + shift);
        let bore = |axis: usize| {
            let mut base = [0.0; 3];
            let mut direction = [0.0; 3];
            base[axis] = -0.3;
            direction[axis] = 1.0;
            cylinder(moved(base), direction, 0.11, 0.6)
        };
        let boundary = Boundary::new(&Difference::new(
            Intersection::new(
                cuboid(moved([-0.22; 3]), moved([0.22; 3]))?,
                sphere(moved([0.0; 3]), 0.29)?,
            ),
            UnionAll::new(vec![bore(0)?, bore(1)?, bore(2)?]),
        ))?;
        points(&mut Lcg(9), 100)
            .into_iter()
            .map(|point| {
                let from = from_fn(|i| 0.3 * point[i].value() + shift).into();
                let projection = boundary.project(&from).ok_or("no projection")?;
                Ok((projection.point - from).norm().value())
            })
            .collect()
    };
    let home = distances(0.0)?;
    [1.0e4, 1.0e7, 1.0e8].into_iter().try_for_each(|shift| {
        home.iter().zip(distances(shift)?).for_each(|(home, away)| {
            assert!(
                (home - away).abs() < 1.0e-6,
                "{home} or {away} at {shift:e}"
            )
        });
        Ok(())
    })
}

#[test]
fn a_ball_far_from_the_origin_is_projected_onto() -> Result<(), &'static str> {
    [5.0e6, 1.0e7, 2.0e7, 1.0e9]
        .into_iter()
        .try_for_each(|shift| {
            let boundary = Boundary::new(&sphere([shift; 3], 0.5)?)?;
            points(&mut Lcg(5), 1000).into_iter().try_for_each(|point| {
                let from: Coordinate<3> = from_fn(|i| point[i].value() + shift).into();
                let away = (&from - &Coordinate::from([shift; 3])).norm().value();
                let found = boundary.project(&from).ok_or("no projection")?.point;
                let gap = ((found - from).norm().value() - (away - 0.5).abs()).abs();
                assert!(gap < 1.0e-5, "{gap:e} at {shift:e}");
                Ok(())
            })
        })
}

#[test]
fn a_boundary_is_a_solid() -> Result<(), AssertionError> {
    let boundary = Boundary::new(&Difference::new(
        cuboid([-0.5; 3], [0.5; 3])?,
        cylinder([0.1, 0.0, -0.6], [0.0, 0.0, 1.0], 0.2, 1.2)?,
    ))?;
    let inside = |point: &Coordinate<3>| {
        let [x, y, z] = [point[0].value(), point[1].value(), point[2].value()];
        x.abs().max(y.abs()).max(z.abs()) < 0.5 && (x - 0.1).hypot(y) > 0.2
    };
    let points = points(&mut Lcg(17), 1000);
    assert_contract(&boundary, &points, 1.0, inside)?;
    assert_lipschitz(&boundary, &points, 1.0)
}

#[test]
fn a_nearest_point_on_an_edge_is_found_closely() -> Result<(), AssertionError> {
    let solid = cylinder([0.013, -0.007, -0.146], [0.0, 0.0, 1.0], 0.17, 0.3)?;
    let boundary = Boundary::new(&solid)?;
    points(&mut Lcg(3), 2000).iter().try_for_each(|point| {
        let found = boundary.project(point).ok_or("no point")?.point;
        let expected = solid.project(point).ok_or("no point")?.point;
        assert!((&found - &expected).norm().value() < 1.0e-10);
        Ok(())
    })
}

#[test]
fn equal_cylinders_that_are_nearly_parallel_keep_their_crease() -> Result<(), &'static str> {
    [3.0e-4, 5.0e-5, 1.0e-5, 1.0e-6, 1.0e-7]
        .into_iter()
        .try_for_each(|tilt| {
            [1.0, -1.0].into_iter().try_for_each(|sense| {
                let other = Coordinate::from([tilt, 0.0, 1.0]).normalized() * sense;
                let boundary = Boundary::new(&Union::new(
                    cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5, 1.0)?,
                    Cylinder::new(
                        [0.6, 0.0, if sense > 0.0 { 0.0 } else { 1.0 }].into(),
                        other,
                        Quantity::new(0.5),
                        Quantity::new(1.0),
                    )?,
                ))?;
                [([0.3, 0.3, 0.5], -0.1), ([0.3, 0.35, 0.5], -0.05)]
                    .into_iter()
                    .for_each(|(point, expected)| {
                        let distance = boundary.signed_distance(&point.into()).value();
                        assert!(
                            (distance - expected).abs() < 1.0e-3,
                            "{distance} at {tilt:e}, {sense}"
                        );
                    });
                Ok(())
            })
        })
}

#[test]
fn surfaces_that_all_but_coincide_leave_no_holes() -> Result<(), &'static str> {
    let rounded = [0.6_f32 as f64, 0.8_f32 as f64, 0.0];
    let rods = |other: [f64; 3]| {
        Boundary::new(&Union::new(
            cylinder([0.0; 3], [0.6, 0.8, 0.0], 0.5, 1.0)?,
            cylinder([0.3, 0.4, 0.0], other, 0.5, 1.0)?,
        ))
    };
    let balls = |shift: Scalar| {
        Boundary::new(&Union::new(
            sphere([0.0; 3], 0.5)?,
            sphere([shift, 0.0, 0.0], 0.5)?,
        ))
    };
    [
        (rods([0.6, 0.8, 0.0])?, rods(rounded)?),
        (balls(0.0)?, balls(2.0e-9)?),
    ]
    .into_iter()
    .try_for_each(|(exact, near)| {
        points(&mut Lcg(11), 400).into_iter().try_for_each(|point| {
            let gap = (exact.signed_distance(&point) - near.signed_distance(&point)).abs();
            assert!(gap.value() < 1.0e-6, "{gap:?} at {point:?}");
            Ok(())
        })
    })
}

#[test]
fn surfaces_that_only_touch_make_no_boundary_beside_where_they_do() -> Result<(), &'static str> {
    let boundary = Boundary::new(&Union::new(
        Difference::new(cuboid([-1.0; 3], [1.0; 3])?, sphere([0.0; 3], 0.1)?),
        sphere([0.2, 0.0, 0.0], 0.3)?,
    ))?;
    [0.0, 1.0e-4, 1.5e-4, 2.0e-4]
        .into_iter()
        .for_each(|angle: Scalar| {
            let at = |radius: Scalar| -> Coordinate<3> {
                [-radius * angle.cos(), radius * angle.sin(), 0.0].into()
            };
            assert!(!boundary.on_boundary(&at(0.1)), "at {angle:e}");
            let distance = boundary.signed_distance(&at(0.05)).value();
            assert!((distance + 0.95).abs() < 1.0e-3, "{distance} at {angle:e}");
        });
    Ok(())
}

#[test]
fn the_rim_of_a_hole_far_smaller_than_the_solid_is_found() -> Result<(), &'static str> {
    let radius = 7.0e-5;
    let boundary = Boundary::new(&Difference::new(
        cuboid([-1.0; 3], [1.0; 3])?,
        cylinder([0.1, 0.2, -2.0], [0.0, 0.0, 1.0], radius, 4.0)?,
    ))?;
    let query = [0.1 + 0.5 * radius, 0.2, 1.0 + 0.2 * radius].into();
    let distance = boundary.signed_distance(&query).value();
    let expected = (0.5 * radius).hypot(0.2 * radius);
    assert!((distance - expected).abs() < 1.0e-9, "{distance}");
    Ok(())
}
