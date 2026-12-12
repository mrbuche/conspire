use super::super::{
    Delaunay, DelaunayError, INFINITE, Predicates,
    test::{check, coordinates},
};

fn surrounded<const D: usize>(corners: &[[f64; D]])
where
    Delaunay<D>: Predicates<D>,
{
    let mut mirrored = corners.to_vec();
    mirrored.swap(1, 2);
    [corners.to_vec(), mirrored].iter().for_each(|corners| {
        let delaunay = Delaunay::new(coordinates(corners)).unwrap();
        assert_eq!(delaunay.len(), D + 2);
        assert_eq!(
            (0..delaunay.len())
                .filter(|&simplex| delaunay.nodes(simplex).contains(&INFINITE))
                .count(),
            D + 1
        );
        check(&delaunay)
    })
}

#[test]
fn the_first_triangle_is_surrounded_by_three_infinite_ones() {
    surrounded(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
}

#[test]
fn the_first_tetrahedron_is_surrounded_by_four_infinite_ones() {
    surrounded(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
}

#[test]
fn a_point_that_is_not_finite_is_an_error_naming_it() {
    [f64::NAN, f64::INFINITY].into_iter().for_each(|value| {
        assert_eq!(
            Delaunay::try_from(coordinates(&[
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [value, 0.0]
            ]))
            .err(),
            Some(DelaunayError::NonFinite(3))
        )
    })
}
