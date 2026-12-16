use super::Intersection;
use crate::geometry::csg::ops::test::{Probe, sides_are_the_signs_of_the_distances};
use crate::{
    geometry::{csg::ops::test::check, mesh::test::solid, solid::SolidOracle},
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
