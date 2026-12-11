#[cfg(test)]
mod test;

use super::{super::orient2d::orient2d_planar, incircle_metric};
use core::{array::from_fn, cmp::Ordering};

/// The in-circle test of points in the plane, with ties between cocircular points broken by their
/// `ranks`, as [`insphere_perturbed`](super::super::insphere_perturbed) does for spheres.
///
/// It is zero only if all four points are collinear.
pub(crate) fn incircle_perturbed_planar(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
    ranks: [usize; 4],
) -> Ordering {
    incircle_metric(a, b, c, d, [1.0, 0.0, 1.0]).then_with(|| tie([a, b, c, d], ranks))
}

/// The sign of the perturbation, for points that are cocircular.
fn tie(points: [[f64; 2]; 4], ranks: [usize; 4]) -> Ordering {
    let mut order = [0, 1, 2, 3];
    order.sort_unstable_by_key(|&point| ranks[point]);
    order
        .into_iter()
        .map(|lifted| {
            let [p, q, r] = from_fn(|i| points[i + usize::from(i >= lifted)]);
            let cofactor = orient2d_planar(p, q, r);
            if lifted % 2 == 1 {
                cofactor.reverse()
            } else {
                cofactor
            }
        })
        .find(|&sign| sign != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}
