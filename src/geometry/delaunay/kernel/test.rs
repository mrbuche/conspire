use super::super::{Delaunay, DelaunayError, Predicates, test::coordinates};
use crate::{
    geometry::Coordinate,
    math::{
        Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};

#[test]
fn repeated_and_collinear_points_are_passed_over_for_the_first_triangle()
-> Result<(), AssertionError> {
    let nodes = Delaunay::first(&coordinates(&[
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [0.0, 1.0],
    ]))?;
    assert_eq!(nodes, [0, 2, 4]);
    Ok(())
}

#[test]
fn repeated_collinear_and_coplanar_points_are_passed_over_for_the_first_tetrahedron()
-> Result<(), AssertionError> {
    let nodes = Delaunay::first(&coordinates(&[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))?;
    assert_eq!(nodes, [0, 2, 4, 6]);
    Ok(())
}

#[test]
fn points_on_one_line_have_no_triangulation() {
    let flat: [&[[f64; 2]]; 3] = [
        &[[0.0, 0.0], [1.0, 0.0]],
        &[[1.0, 1.0]; 4],
        &[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
    ];
    flat.iter().for_each(|points| {
        assert_eq!(
            Delaunay::new(coordinates(points)).err(),
            Some(DelaunayError::Flat)
        )
    })
}

#[test]
fn points_in_one_plane_have_no_tetrahedralization() {
    let flat: [&[[f64; 3]]; 4] = [
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[[1.0, 1.0, 1.0]; 5],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
        ],
    ];
    flat.iter().for_each(|points| {
        assert_eq!(
            Delaunay::new(coordinates(points)).err(),
            Some(DelaunayError::Flat)
        )
    })
}

#[test]
fn the_smallest_circle_through_two_points_has_them_as_a_diameter() -> Result<(), AssertionError> {
    let (a, b): (Coordinate<2>, Coordinate<2>) = ([0.0, 0.0].into(), [4.0, 2.0].into());
    let (center, radius) = Delaunay::<2>::face_sphere([&a, &b]);
    Assert::default().eq_within_tols(center, &Coordinate::const_from([2.0, 1.0]))?;
    Assert::default().eq_within_tols(radius, &Length::meters(5f64.sqrt()))
}

#[test]
fn the_smallest_sphere_through_three_points_has_their_circle_on_it() -> Result<(), AssertionError> {
    let face = |points: [[f64; 3]; 3]| {
        let [a, b, c]: [Coordinate<3>; 3] = points.map(Into::into);
        Delaunay::<3>::face_sphere([&a, &b, &c])
    };
    let (center, radius) = face([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);
    Assert::default().eq_within_tols(center, &Coordinate::const_from([1.0, 1.0, 0.0]))?;
    Assert::default().eq_within_tols(radius, &Length::meters(2f64.sqrt()))?;
    let (center, radius) = face([[0.0, 0.0, 3.0], [4.0, 0.0, 3.0], [0.0, 3.0, 3.0]]);
    Assert::default().eq_within_tols(center, &Coordinate::const_from([2.0, 1.5, 3.0]))?;
    Assert::default().eq_within_tols(radius, &Length::meters(2.5))?;
    let (center, radius) = face([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1.0, 0.1, 1.0]]);
    let distances = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1.0, 0.1, 1.0]]
        .map(|point| (&Coordinate::<3>::from(point) - &center).norm());
    distances
        .iter()
        .try_for_each(|distance| Assert::default().eq_within_tols(*distance, &radius))
}
