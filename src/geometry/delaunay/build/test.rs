use super::super::{
    Delaunay, DelaunayError, INFINITE, Predicates,
    test::{check, coordinates},
};
use crate::math::assert::AssertionError;

fn surrounded<const D: usize>(corners: &[[f64; D]]) -> Result<(), AssertionError>
where
    Delaunay<D>: Predicates<D>,
{
    let mut mirrored = corners.to_vec();
    mirrored.swap(1, 2);
    for corners in [corners.to_vec(), mirrored].iter() {
        let delaunay = Delaunay::new(coordinates(corners))?;
        assert_eq!(delaunay.len(), D + 2);
        assert_eq!(
            (0..delaunay.len())
                .filter(|&simplex| delaunay.nodes(simplex).contains(&INFINITE))
                .count(),
            D + 1
        );
        check(&delaunay)?
    }
    Ok(())
}

#[test]
fn the_first_triangle_is_surrounded_by_three_infinite_ones() -> Result<(), AssertionError> {
    surrounded(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])?;
    Ok(())
}

#[test]
fn the_first_tetrahedron_is_surrounded_by_four_infinite_ones() -> Result<(), AssertionError> {
    surrounded(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])?;
    Ok(())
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
