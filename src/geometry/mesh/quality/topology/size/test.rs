use super::{circumradius, is_within};
use crate::{
    geometry::{Coordinate, mesh::quality::topology::adjacency::Tetrahedra},
    math::assert::{Assert, AssertionError},
    units::Length,
};

fn radius_of(nodes: [[f64; 3]; 4]) -> f64 {
    let [a, b, c, d] = nodes.map(Coordinate::from);
    circumradius([&a, &b, &c, &d]).value()
}

const REGULAR: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];
const CORNER: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

#[test]
fn the_circumradius_of_a_regular_tetrahedron_and_of_the_corner_of_a_cube_are_known()
-> Result<(), AssertionError> {
    Assert::default().eq_within_tols(radius_of(REGULAR), &3.0f64.sqrt())?;
    Assert::default().eq_within_tols(radius_of(CORNER), &(3.0f64.sqrt() / 2.0))
}

#[test]
fn the_circumradius_of_a_tetrahedron_on_a_plane_is_not_a_finite_number() {
    let flat = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    assert!(!radius_of(flat).is_finite());
}

#[test]
fn a_radius_is_within_a_cap_if_it_is_a_finite_number_that_is_no_larger() {
    let meters = Length::meters;
    assert!(is_within(meters(1.0), meters(1.0)));
    assert!(is_within(meters(0.5), meters(1.0)));
    assert!(!is_within(meters(1.5), meters(1.0)));
    assert!(!is_within(meters(f64::INFINITY), meters(f64::INFINITY)));
    assert!(!is_within(meters(f64::NAN), meters(1.0)));
}

#[test]
fn the_largest_radius_of_a_mesh_and_the_most_that_a_change_may_make_are_found_from_those_there_are()
{
    let points = CORNER
        .iter()
        .chain(&REGULAR)
        .copied()
        .collect::<Vec<_>>()
        .into();
    let flat = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
    .into();
    let tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [4, 5, 6, 7]]).unwrap();
    let corner = 3.0f64.sqrt() / 2.0;
    let largest = tetrahedra.largest_circumradius(&points).value();
    assert!((largest - 3.0f64.sqrt()).abs() < 1e-12);
    let cap = |limit: f64, old: Vec<usize>| {
        tetrahedra
            .cap(&points, old.into_iter(), Length::meters(limit))
            .value()
    };
    assert_eq!(cap(5.0, vec![0, 1]), 5.0);
    assert!((cap(0.0, vec![0]) - corner).abs() < 1e-12);
    assert!((cap(0.0, vec![0, 1]) - 3.0f64.sqrt()).abs() < 1e-12);
    assert!((cap(1.0, vec![0]) - 1.0).abs() < 1e-12);
    let one = Tetrahedra::new(vec![[0, 1, 2, 3]]).unwrap();
    assert_eq!(one.largest_circumradius(&flat).value(), 0.0);
}
