use super::super::{Delaunay, DelaunayError, Predicates, test::coordinates};

#[test]
fn repeated_and_collinear_points_are_passed_over_for_the_first_triangle() {
    let nodes = Delaunay::first(&coordinates(&[
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [0.0, 1.0],
    ]))
    .unwrap();
    assert_eq!(nodes, [0, 2, 4]);
}

#[test]
fn repeated_collinear_and_coplanar_points_are_passed_over_for_the_first_tetrahedron() {
    let nodes = Delaunay::first(&coordinates(&[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();
    assert_eq!(nodes, [0, 2, 4, 6]);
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
