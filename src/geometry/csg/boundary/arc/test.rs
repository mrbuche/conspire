use super::{Arcs, Edge, Fin};
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{
            Boundary, Cuboid, Cylinder, Sphere,
            boundary::{HalfSpaces, Surface, curve::frame},
            ops::{Difference, Intersection, Union, UnionAll},
        },
    },
    math::{CrossProduct, Quantity, Scalar, Tensor},
    units::Length,
};
use core::f64::consts::PI;

pub(super) fn cuboid(low: [f64; 3], high: [f64; 3]) -> Result<Cuboid, &'static str> {
    Cuboid::new(low.into(), high.into())
}

pub(super) fn cylinder(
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

pub(super) fn sphere(center: [f64; 3], radius: f64) -> Result<Sphere, &'static str> {
    Sphere::new(center.into(), Quantity::new(radius))
}

pub(super) fn three_bores() -> Result<Boundary, &'static str> {
    let bore = |axis: usize| {
        let mut base = [0.0; 3];
        let mut direction = [0.0; 3];
        base[axis] = -0.3;
        direction[axis] = 1.0;
        cylinder(base, direction, 0.11, 0.6)
    };
    Boundary::new(&Difference::new(
        Intersection::new(cuboid([-0.22; 3], [0.22; 3])?, sphere([0.0; 3], 0.29)?),
        UnionAll::new(vec![bore(0)?, bore(1)?, bore(2)?]),
    ))
}

fn count(arcs: &Arcs) -> [usize; 3] {
    [Edge::Sharp, Edge::Smooth, Edge::Cusp]
        .map(|edge| arcs.arcs.iter().filter(|arc| arc.edge == edge).count())
}

fn length(arcs: &Arcs) -> Scalar {
    arcs.arcs
        .iter()
        .map(|arc| {
            (0..1000)
                .map(|i| {
                    (arcs.point(arc, (i + 1) as Scalar / 1000.0)
                        - arcs.point(arc, i as Scalar / 1000.0))
                    .norm()
                    .value()
                })
                .sum::<Scalar>()
        })
        .sum()
}

pub(super) fn arcs(boundary: &Boundary) -> Arcs {
    let arcs = boundary.arcs();
    arcs.arcs.iter().for_each(|arc| {
        [0.1, 0.37, 0.5, 0.93].into_iter().for_each(|fraction| {
            let point = arcs.point(arc, fraction);
            assert!(
                boundary.on_boundary(&point),
                "off the boundary at {point:?}"
            )
        })
    });
    assert_fins(boundary, &arcs);
    assert_loops(&arcs);
    arcs
}

fn assert_fins(boundary: &Boundary, found: &Arcs) {
    let mut balance = vec![];
    found.arcs.iter().for_each(|arc| {
        let point = found.point(arc, 0.377);
        let tangent = (found.point(arc, 0.377001) - found.point(arc, 0.376999)).normalized();
        let length = (&point - found.point(arc, 0.0)).norm().value();
        let step = (boundary.size.value() * 1.0e-4).min(length * 0.1);
        let forward = arc.fins.iter().filter(|fin| fin.forward).count();
        let face = |fin: &Fin| (fin.surface, fin.flipped);
        assert!(
            arc.edge != Edge::Smooth || arc.fins.iter().any(|fin| face(fin) != face(&arc.fins[0])),
            "a face runs straight on by {point:?}"
        );
        assert!(
            forward > 0 && 2 * forward == arc.fins.len(),
            "{:?}",
            arc.fins
        );
        let into = arc
            .fins
            .iter()
            .map(|fin| {
                let surface = &boundary.surfaces[fin.surface];
                let sign = if fin.flipped { -1.0 } else { 1.0 };
                let along = &tangent * if fin.forward { 1.0 } else { -1.0 };
                let into = (surface.normal(&point) * sign).cross(&along);
                let beside = [1.0, 0.1].into_iter().any(|shorter| {
                    let place = surface.foot(
                        &(&point + &into * Quantity::<Length>::new(step * shorter)),
                        boundary.tolerance,
                    );
                    boundary.face(&place, fin.surface) == Some(sign)
                });
                assert!(beside, "no face by {point:?} for {fin:?}");
                if let Some([start, end]) = arc.ends {
                    let [from, to] = if fin.forward {
                        [start, end]
                    } else {
                        [end, start]
                    };
                    balance.push((from, fin.surface, fin.flipped, -1));
                    balance.push((to, fin.surface, fin.flipped, 1));
                }
                into
            })
            .collect::<Vec<_>>();
        let [first, second] = [into[0].clone(), tangent.cross(&into[0])];
        let angles = into
            .iter()
            .map(|next| (next * &second).atan2(next * &first).value())
            .collect::<Vec<_>>();
        let around = angles
            .iter()
            .zip(angles.iter().cycle().skip(1))
            .map(|(from, to)| (to - from + 1.0e-2).rem_euclid(2.0 * PI) - 1.0e-2)
            .sum::<Scalar>();
        assert!(around < 2.0 * PI + 0.5, "out of order at {point:?}")
    });
    balance.iter().for_each(|&(vertex, surface, flipped, _)| {
        let sum = balance
            .iter()
            .filter(|&&(v, s, f, _)| (v, s, f) == (vertex, surface, flipped))
            .map(|&(.., change)| change)
            .sum::<i32>();
        assert_eq!(
            sum, 0,
            "face {surface} is open at {:?}",
            found.vertices[vertex]
        )
    })
}

pub(super) fn assert_loops(found: &Arcs) {
    let mut fins = found
        .arcs
        .iter()
        .enumerate()
        .flat_map(|(index, arc)| {
            arc.fins
                .iter()
                .map(move |fin| (index, fin.surface, fin.flipped, fin.forward))
        })
        .collect::<Vec<_>>();
    found.faces.iter().for_each(|face| {
        face.loops.iter().for_each(|steps| {
            steps
                .iter()
                .enumerate()
                .for_each(|(at, &(index, forward))| {
                    let fin = (index, face.surface, face.flipped, forward);
                    let position = fins.iter().position(|&other| other == fin);
                    fins.swap_remove(position.expect("a fin that is walked once"));
                    let (next, onward) = steps[(at + 1) % steps.len()];
                    match (found.arcs[index].ends, found.arcs[next].ends) {
                        (Some(ends), Some(others)) => {
                            assert_eq!(ends[forward as usize], others[!onward as usize])
                        }
                        _ => assert_eq!(steps.len(), 1),
                    }
                })
        })
    });
    assert!(fins.is_empty(), "fins that no loop walks: {fins:?}")
}

fn assert_closed(found: &Arcs) {
    let ends = found
        .arcs
        .iter()
        .flat_map(|arc| [found.point(arc, 0.0), found.point(arc, 1.0)])
        .collect::<Vec<_>>();
    ends.iter().for_each(|end| {
        let meeting = ends
            .iter()
            .filter(|&other| (other - end).norm() < Quantity::new(1.0e-4))
            .count();
        assert!(meeting > 1, "an arc ends alone at {end:?}")
    });
}

#[test]
fn a_box_has_its_edges() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&cuboid([0.0; 3], [1.0, 2.0, 3.0])?)?);
    assert_eq!(count(&found), [12, 0, 0]);
    assert!((length(&found) - 24.0).abs() < 1.0e-9);
    assert_closed(&found);
    Ok(())
}

#[test]
fn flush_boxes_have_the_edges_of_one() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        cuboid([0.0; 3], [1.0; 3])?,
        cuboid([1.0, 0.0, 0.0], [2.0, 1.0, 1.0])?,
    ))?);
    assert_eq!(count(&found), [12, 0, 0]);
    assert!((length(&found) - 16.0).abs() < 1.0e-9);
    assert_closed(&found);
    Ok(())
}

#[test]
fn a_flush_bore_has_a_sharp_mouth_and_floor() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Difference::new(
        cuboid([0.0; 3], [1.0; 3])?,
        cylinder([0.5, 0.5, 0.5], [0.0, 0.0, 1.0], 0.25, 0.5)?,
    ))?);
    assert_eq!(count(&found), [14, 0, 0]);
    assert!((length(&found) - 12.0 - PI).abs() < 1.0e-4);
    assert_closed(&found);
    Ok(())
}

#[test]
fn a_rounded_end_is_smooth() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5, 1.0)?,
        sphere([0.0, 0.0, 1.0], 0.5)?,
    ))?);
    assert_eq!(count(&found), [1, 1, 0]);
    assert!((length(&found) - 2.0 * PI).abs() < 1.0e-4);
    Ok(())
}

#[test]
fn cylinders_that_touch_make_a_cusp() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5, 1.0)?,
        cylinder([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5, 1.0)?,
    ))?);
    assert_eq!(count(&found), [4, 0, 1]);
    assert!(
        found
            .arcs
            .iter()
            .all(|arc| arc.fins.len() == if arc.edge == Edge::Cusp { 4 } else { 2 })
    );
    assert!((length(&found) - 4.0 * PI - 1.0).abs() < 1.0e-4);
    assert_closed(&found);
    Ok(())
}

#[test]
fn a_surface_that_barely_cuts_a_curve_is_not_missed() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Intersection::new(
        sphere([0.0; 3], 1.0)?,
        cuboid([-2.0, -2.0, 0.0], [1.0 - 1.0e-6, 2.0, 2.0])?,
    ))?);
    assert_eq!(count(&found), [3, 0, 0]);
    assert_closed(&found);
    Ok(())
}

#[test]
fn three_bores_have_closed_arcs() -> Result<(), &'static str> {
    let found = arcs(&three_bores()?);
    assert_closed(&found);
    let [_, smooth, cusp] = count(&found);
    assert_eq!([smooth, cusp], [0, 0]);
    let circles = 6.0 * 2.0 * PI * (0.11 + (0.29_f64.powi(2) - 0.22_f64.powi(2)).sqrt());
    let steps = 1000;
    let eighth = (0..steps)
        .map(|i| {
            let angle = 0.25 * PI * (i as Scalar + 0.5) / steps as Scalar;
            (1.0 + angle.sin().powi(2)).sqrt() * 0.25 * PI / steps as Scalar
        })
        .sum::<Scalar>();
    let creases = 6.0 * 4.0 * 0.11 * eighth;
    let gap = length(&found) - circles - creases;
    assert!(gap.abs() < 1.0e-4, "{gap}");
    Ok(())
}

#[test]
fn a_bore_that_touches_from_within_is_cut_where_it_does() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Difference::new(
        cylinder([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 0.5, 2.0)?,
        cylinder([-1.0, 0.2, 0.0], [1.0, 0.0, 0.0], 0.3, 2.0)?,
    ))?);
    assert_closed(&found);
    assert_eq!(
        found.arcs.iter().filter(|arc| arc.ends.is_some()).count(),
        2
    );
    let touch = Coordinate::from([0.0, 0.5, 0.0]);
    assert!(found.arcs.iter().any(|arc| {
        [0.0, 1.0]
            .into_iter()
            .any(|end| (found.point(arc, end) - &touch).norm().value() < 1.0e-6)
    }));
    Ok(())
}

#[test]
fn a_surface_touching_at_an_end_of_an_arc_does_not_put_it_on_the_boundary()
-> Result<(), &'static str> {
    arcs(&Boundary::new(&Union::new(
        Intersection::new(
            cylinder([-0.25, -0.5, 0.25], [0.0, 1.0, 0.0], 0.25, 1.25)?,
            cylinder([0.0, 0.0, -0.25], [0.0, 1.0, 0.0], 0.75, 0.75)?,
        ),
        cylinder([-0.5, 0.25, 0.5], [1.0, 0.0, 0.0], 0.5, 1.0)?,
    ))?);
    Ok(())
}

#[test]
fn corners_close_together_are_not_merged() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Intersection::new(
        sphere([0.0; 3], 1.0)?,
        cuboid([-2.0, -2.0, 0.0], [0.6, 0.8 + 1.0e-6, 2.0])?,
    ))?);
    assert_eq!(count(&found), [6, 0, 0]);
    assert_closed(&found);
    Ok(())
}

#[test]
fn a_touch_far_from_the_origin_is_found_as_closely_as_one_near_it() -> Result<(), &'static str> {
    [1.0, 30.0, 300.0, 1000.0, 3000.0]
        .into_iter()
        .try_for_each(|far| {
            let at = |[x, y, z]: [f64; 3]| [x + far, y + 0.7 * far, z - 0.4 * far];
            let rod = arcs(&Boundary::new(&Difference::new(
                cylinder(at([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0], 0.5, 2.0)?,
                cylinder(at([-1.0, 0.2, 0.0]), [1.0, 0.0, 0.0], 0.3, 2.0)?,
            ))?);
            assert_eq!((rod.arcs.len(), rod.vertices.len()), (4, 1), "at {far}");
            let ball = arcs(&Boundary::new(&Difference::new(
                sphere(at([0.0; 3]), 0.5)?,
                cylinder(at([0.2, 0.0, -1.0]), [0.0, 0.0, 1.0], 0.3, 2.0)?,
            ))?);
            assert_eq!(ball.vertices.len(), 1, "at {far}");
            Ok(())
        })
}

#[test]
fn a_solid_far_from_the_origin_has_the_edges_it_has_near_it() -> Result<(), &'static str> {
    (0..8).try_for_each(|turn| {
        let (lean, around) = (0.7 * turn as f64, 2.4 * turn as f64);
        let up = Direction::const_from([
            lean.sin() * around.cos(),
            lean.sin() * around.sin(),
            lean.cos(),
        ]);
        let [along, across] = frame(&up);
        let found = |far: f64| -> Result<_, &'static str> {
            let out = |direction: &Direction<3>, away| {
                let origin = [far, 0.7 * far, -0.4 * far];

                [0, 1, 2]
                    .map(|axis| origin[axis] + direction[axis].value() * away)
                    .into()
            };
            let slab = |normal, low, high| {
                [
                    HalfSpaces::Inside(Surface::Plane {
                        point: out(normal, high),
                        normal: normal.clone(),
                    }),
                    HalfSpaces::Inside(Surface::Plane {
                        point: out(normal, low),
                        normal: normal * -1.0,
                    }),
                ]
            };
            let block = HalfSpaces::Intersection(
                [
                    slab(&along, -0.5, 0.5),
                    slab(&across, -0.5, 0.5),
                    slab(&up, 0.0, 1.0),
                ]
                .into_iter()
                .flatten()
                .collect(),
            );
            let rod = HalfSpaces::Intersection(
                slab(&up, 0.5, 1.5)
                    .into_iter()
                    .chain([HalfSpaces::Inside(Surface::Cylinder {
                        point: out(&up, 0.5),
                        axis: up.clone(),
                        radius: Quantity::new(0.5),
                    })])
                    .collect(),
            );
            let found = arcs(&Boundary::new(&HalfSpaces::Union(vec![block, rod]))?);
            Ok((found.arcs.len(), found.vertices.len(), found.faces.len()))
        };
        let near = found(0.0)?;
        [1.0e3, 1.0e4].into_iter().try_for_each(|far| {
            assert_eq!(found(far)?, near, "turn {turn} at {far}");
            Ok(())
        })
    })
}
