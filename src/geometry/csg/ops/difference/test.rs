use super::Difference;
use crate::geometry::csg::ops::test::{Probe, sides_are_the_signs_of_the_distances};
use crate::geometry::csg::{Cuboid, Sphere};
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::ops::{
            Union,
            test::{check, grid},
        },
        mesh::test::solid,
        oracle::{SolidOracle, SurfaceOracle},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
};

#[test]
fn overlapping_difference_matches_outer_minus_inner() -> Result<(), AssertionError> {
    let (outer, inner) = (solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let oracle = Difference::new(solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let counts = check(&oracle, |point| {
        outer
            .signed_distance(point)
            .max(-inner.signed_distance(point))
    })?;
    assert!(counts.found() > 0);
    Ok(())
}

#[test]
fn cavity_wall_normal_points_into_the_cavity() -> Result<(), AssertionError> {
    let oracle = Difference::new(solid([0.0; 3], [1.0; 3]), solid([0.3; 3], [0.7; 3]));
    let cavity = oracle
        .project(&Coordinate::from([0.5, 0.5, 0.25]))
        .unwrap()
        .normal;
    Assert::default().eq_within_tols(&cavity, &Direction::from([0.0, 0.0, 1.0]))?;
    let outer = oracle
        .project(&Coordinate::from([0.5, 0.5, 0.05]))
        .unwrap()
        .normal;
    Assert::default().eq_within_tols(&outer, &Direction::from([0.0, 0.0, -1.0]))
}

#[test]
fn nested_difference_always_projects() -> Result<(), AssertionError> {
    let (outer, inner) = (solid([0.0; 3], [1.0; 3]), solid([0.3; 3], [0.7; 3]));
    let oracle = Difference::new(solid([0.0; 3], [1.0; 3]), solid([0.3; 3], [0.7; 3]));
    let counts = check(&oracle, |point| {
        outer
            .signed_distance(point)
            .max(-inner.signed_distance(point))
    })?;
    assert_eq!(counts.missing, 0);
    assert_eq!(counts.inexact, 0);
    Ok(())
}

#[test]
fn an_inexact_operand_makes_the_difference_inexact() {
    let union = || Union::new(solid([0.0; 3], [0.7; 3]), solid([0.3; 3], [1.0; 3]));
    let difference = Difference::new(union(), solid([5.0; 3], [5.2; 3]));
    let points = grid();
    let inexact: Vec<_> = points
        .iter()
        .filter(|point| {
            union()
                .project(point)
                .is_some_and(|projection| !projection.exact)
        })
        .collect();
    assert!(!inexact.is_empty());
    inexact.iter().for_each(|point| {
        assert!(!difference.project(point).unwrap().exact);
    })
}

#[test]
fn a_point_is_inside_a_difference_if_it_is_inside_the_outer_and_not_the_inner_without_a_distance_being_found()
 {
    let (outer, inner) = (Probe::new([0.0; 3], 0.9), Probe::new([0.6; 3], 0.5));
    let oracle = Difference::new(outer, inner);
    sides_are_the_signs_of_the_distances(&oracle, || {
        let operands = [&oracle.outer, &oracle.inner];
        (
            operands.iter().map(|probe| probe.distances.get()).sum(),
            operands.iter().map(|probe| probe.sides.get()).sum(),
        )
    });
}

#[test]
fn the_curvature_of_a_difference_is_that_of_the_solid_whose_surface_the_point_is_on()
-> Result<(), AssertionError> {
    let oracle = Difference::new(
        Sphere::new([0.0; 3].into(), Quantity::new(4.0))?,
        Sphere::new([2.0, 0.0, 0.0].into(), Quantity::new(1.0))?,
    );
    let at = |x: f64| {
        oracle
            .curvature(&[x, 0.0, 0.0].into())
            .map(|found| found.value())
            .ok_or("a difference of spheres knows its curvature")
    };
    assert!((at(-4.0)? - 0.25).abs() < 1e-12);
    assert!((at(1.0)? - 1.0).abs() < 1e-12);
    let flat = Difference::new(
        Sphere::new([0.0; 3].into(), Quantity::new(4.0))?,
        Cuboid::new([1.0; 3].into(), [2.0; 3].into())?,
    );
    assert!(flat.curvature(&[1.5, 1.5, 1.0].into()).is_none());
    Ok(())
}
