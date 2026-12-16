#[cfg(test)]
mod test;

use super::{super::orient3d, insphere};
use crate::geometry::Coordinate;
use core::{array::from_fn, cmp::Ordering};

/// [`insphere`] with ties between cospherical points broken by their `ranks`, which should be
/// distinct, as the indices of the points are.[^1]
///
/// Each point is taken to be lifted a little higher than its squared length, the lowest rank by
/// far the most, which changes no sign that was not zero. The determinant is then decided by the
/// first of the points, by rank, whose four others are not coplanar. The answer reverses on
/// swapping two points along with their ranks, and is zero only if all five points are coplanar.
///
/// Only the lifting is perturbed, never the coordinates, so [`orient3d`](super::super::orient3d)
/// needs no counterpart.
///
/// [^1]: J. R. Shewchuk, [Discrete Comput. Geom. **39**, 580 (2008)](https://doi.org/10.1007/s00454-008-9060-3).
pub fn insphere_perturbed(
    a: &Coordinate<3>,
    b: &Coordinate<3>,
    c: &Coordinate<3>,
    d: &Coordinate<3>,
    e: &Coordinate<3>,
    ranks: [usize; 5],
) -> Ordering {
    insphere(a, b, c, d, e).then_with(|| tie([a, b, c, d, e], ranks, orient3d))
}

/// The sign of the perturbation, for points that are cospherical.
pub(in crate::geometry::predicates) fn tie<T: Copy>(
    points: [T; 5],
    ranks: [usize; 5],
    orient: impl Fn(T, T, T, T) -> Ordering,
) -> Ordering {
    let mut order = [0, 1, 2, 3, 4];
    order.sort_unstable_by_key(|&point| ranks[point]);
    order
        .into_iter()
        .map(|lifted| {
            let [p, q, r, s] = from_fn(|i| points[i + usize::from(i >= lifted)]);
            let cofactor = orient(p, q, r, s);
            if lifted % 2 == 0 {
                cofactor.reverse()
            } else {
                cofactor
            }
        })
        .find(|&sign| sign != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}
