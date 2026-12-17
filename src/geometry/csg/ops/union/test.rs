use super::Union;
use crate::geometry::csg::ops::test::{Probe, sides_are_the_signs_of_the_distances};
use crate::{
    geometry::{csg::ops::test::check, mesh::test::solid, solid::SolidOracle},
    math::assert::AssertionError,
};

#[test]
fn overlapping_union_matches_the_smaller_distance() -> Result<(), AssertionError> {
    let (first, second) = (solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let oracle = Union::new(solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let counts = check(&oracle, |point| {
        first
            .signed_distance(point)
            .min(second.signed_distance(point))
    })?;
    assert!(counts.found() > 0);
    Ok(())
}

#[test]
fn disjoint_union_always_projects() -> Result<(), AssertionError> {
    let (first, second) = (solid([0.0; 3], [0.2; 3]), solid([0.6; 3], [1.0; 3]));
    let oracle = Union::new(solid([0.0; 3], [0.2; 3]), solid([0.6; 3], [1.0; 3]));
    let counts = check(&oracle, |point| {
        first
            .signed_distance(point)
            .min(second.signed_distance(point))
    })?;
    assert!(counts.exact > 0);
    assert_eq!(counts.inexact, 0);
    assert_eq!(counts.missing, 0);
    Ok(())
}

#[test]
fn a_point_is_inside_a_union_if_it_is_inside_either_without_a_distance_being_found() {
    let (first, second) = (Probe::new([0.0; 3], 0.7), Probe::new([0.6; 3], 0.5));
    let oracle = Union::new(first, second);
    sides_are_the_signs_of_the_distances(&oracle, || {
        let operands = [&oracle.first, &oracle.second];
        (
            operands.iter().map(|probe| probe.distances.get()).sum(),
            operands.iter().map(|probe| probe.sides.get()).sum(),
        )
    });
}
