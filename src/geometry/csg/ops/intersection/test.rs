use super::Intersection;
use crate::geometry::csg::ops::test::{Probe, sides_are_the_signs_of_the_distances};
use crate::{
    geometry::csg::{Cuboid, Sphere},
    math::Quantity,
};
use crate::{
    geometry::{csg::ops::test::check, mesh::test::solid, oracle::SolidOracle},
    math::assert::AssertionError,
};

#[test]
fn intersection_matches_the_larger_distance() -> Result<(), AssertionError> {
    let (first, second) = (solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let oracle = Intersection::new(solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let counts = check(&oracle, |point| {
        first
            .signed_distance(point)
            .max(second.signed_distance(point))
    })?;
    assert!(counts.found() > 0);
    Ok(())
}

#[test]
fn nested_intersection_is_the_inner_solid() -> Result<(), AssertionError> {
    let inner = solid([0.3; 3], [0.7; 3]);
    let oracle = Intersection::new(solid([0.0; 3], [1.0; 3]), solid([0.3; 3], [0.7; 3]));
    let counts = check(&oracle, |point| inner.signed_distance(point))?;
    assert!(counts.exact > 0);
    assert!(counts.inexact > 0);
    assert_eq!(counts.missing, 0);
    Ok(())
}

#[test]
fn a_point_is_inside_an_intersection_if_it_is_inside_both_without_a_distance_being_found() {
    let (first, second) = (Probe::new([0.0; 3], 0.9), Probe::new([0.6; 3], 0.7));
    let oracle = Intersection::new(first, second);
    sides_are_the_signs_of_the_distances(&oracle, || {
        let operands = [&oracle.first, &oracle.second];
        (
            operands.iter().map(|probe| probe.distances.get()).sum(),
            operands.iter().map(|probe| probe.sides.get()).sum(),
        )
    });
}

#[test]
fn the_curvature_of_an_intersection_is_that_of_the_solid_whose_surface_the_point_is_on()
-> Result<(), AssertionError> {
    let oracle = Intersection::new(
        Sphere::new([0.0; 3].into(), Quantity::new(2.0))?,
        Sphere::new([5.0, 0.0, 0.0].into(), Quantity::new(4.0))?,
    );
    let at = |x: f64| {
        oracle
            .curvature(&[x, 0.0, 0.0].into())
            .map(|found| found.value())
            .ok_or("an intersection of spheres knows its curvature")
    };
    assert!((at(2.0)? - 0.5).abs() < 1e-12);
    assert!((at(1.0)? - 0.25).abs() < 1e-12);
    let flat = Intersection::new(
        Cuboid::new([0.0; 3].into(), [1.0; 3].into())?,
        Sphere::new([0.5, 0.5, 0.0].into(), Quantity::new(3.0))?,
    );
    assert!(flat.curvature(&[0.5, 0.5, 0.0].into()).is_none());
    Ok(())
}
