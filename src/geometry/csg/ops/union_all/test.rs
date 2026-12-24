use super::UnionAll;
use crate::geometry::csg::ops::test::{Probe, sides_are_the_signs_of_the_distances};
use crate::{geometry::csg::Sphere, math::Quantity};
use crate::{
    geometry::{
        Coordinate,
        csg::ops::{
            Union,
            test::{check, grid},
        },
        mesh::{Watertight, test::solid},
        oracle::{SolidOracle, SurfaceOracle},
    },
    math::{
        Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};

fn boxes() -> Vec<Watertight> {
    vec![
        solid([0.0; 3], [0.5; 3]),
        solid([0.3; 3], [0.8; 3]),
        solid([0.6; 3], [1.0; 3]),
    ]
}

#[test]
fn union_all_matches_the_smallest_distance() -> Result<(), AssertionError> {
    let solids = boxes();
    let oracle = UnionAll::new(boxes());
    let counts = check(&oracle, |point| {
        solids
            .iter()
            .map(|solid| solid.signed_distance(point))
            .fold(Length::meters(f64::INFINITY), |a, b| a.min(b))
    })?;
    assert!(counts.found() > 0);
    Ok(())
}

#[test]
fn union_all_of_two_is_the_binary_union() -> Result<(), AssertionError> {
    let all = UnionAll::new(vec![solid([0.0; 3], [0.5; 3]), solid([0.3; 3], [0.8; 3])]);
    let pair = Union::new(solid([0.0; 3], [0.5; 3]), solid([0.3; 3], [0.8; 3]));
    grid().iter().try_for_each(|point| {
        Assert::default().eq_within_tols(all.signed_distance(point), &pair.signed_distance(point))
    })
}

#[test]
fn the_empty_union_is_the_empty_set() {
    let oracle = UnionAll::<Watertight>::new(Vec::new());
    let point = Coordinate::from([0.5; 3]);
    assert!(oracle.signed_distance(&point).value().is_infinite());
    assert!(oracle.project(&point).is_none());
}

#[test]
fn a_point_is_inside_the_union_of_solids_if_it_is_inside_any_without_a_distance_being_found() {
    let oracle = UnionAll::new(vec![
        Probe::new([0.0; 3], 0.5),
        Probe::new([0.7; 3], 0.4),
        Probe::new([0.0, 0.7, 0.0], 0.3),
    ]);
    sides_are_the_signs_of_the_distances(&oracle, || {
        (
            oracle.0.iter().map(|probe| probe.distances.get()).sum(),
            oracle.0.iter().map(|probe| probe.sides.get()).sum(),
        )
    });
}

#[test]
fn the_curvature_of_a_union_of_many_is_that_of_the_solid_whose_surface_the_point_is_on()
-> Result<(), AssertionError> {
    let oracle = UnionAll::new(vec![
        Sphere::new([0.0; 3].into(), Quantity::new(1.0))?,
        Sphere::new([5.0, 0.0, 0.0].into(), Quantity::new(2.0))?,
        Sphere::new([0.0, 9.0, 0.0].into(), Quantity::new(4.0))?,
    ]);
    for (point, curvature) in [
        ([-1.0, 0.0, 0.0], 1.0),
        ([7.0, 0.0, 0.0], 0.5),
        ([0.0, 13.0, 0.0], 0.25),
    ] {
        let found = oracle
            .curvature(&point.into())
            .ok_or("a union of spheres knows its curvature")?;
        assert!((found.value() - curvature).abs() < 1e-12);
    }
    assert!(
        UnionAll::<Sphere>::new(vec![])
            .curvature(&[0.0; 3].into())
            .is_none()
    );
    Ok(())
}
