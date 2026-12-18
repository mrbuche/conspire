#[cfg(test)]
pub(super) mod test;

mod along;
mod arithmetic;
mod derived;
mod expansion;
mod incircle;
mod insphere;
mod orient2d;
mod orient3d;
mod placed;

pub use along::{Cutter, along};
pub use derived::{Derived, side};
pub use incircle::incircle;
pub use insphere::{insphere, insphere_perturbed};
pub use orient2d::{orient2d, orient2d_estimate};
pub use orient3d::{collinear, orient3d, orient3d_estimate};
pub(crate) use placed::{Placed, insphere_perturbed_placed, orient3d_placed};
pub(crate) use {
    incircle::{incircle_metric, incircle_perturbed_planar},
    orient2d::orient2d_planar,
};

use crate::geometry::Coordinate;

/// Half the spacing of the floats near one, which the bounds on rounding error are multiples of.
const HALF_EPSILON: f64 = f64::EPSILON / 2.0;

/// Whether the items take at most two distinct values.
///
/// Points that take at most two values in each coordinate are corners of one box, and the squared
/// length is then an affine function of the coordinates on them, which makes their lifted points
/// coplanar. The determinants of the in-circle and in-sphere tests are then exactly zero, however
/// the coordinates round, and a comparison finds that where arithmetic would need expansions.
fn at_most_two<T: PartialEq>(mut items: impl Iterator<Item = T>) -> bool {
    let Some(first) = items.next() else {
        return true;
    };
    let mut others = items.filter(|item| *item != first);
    others
        .next()
        .is_none_or(|second| others.all(|item| item == second))
}

/// The coordinates left after dropping `axis`, in cyclic order.
fn project<const N: usize>(points: [&Coordinate<3>; N], axis: usize) -> [[f64; 2]; N] {
    let (first, second) = ((axis + 1) % 3, (axis + 2) % 3);
    points.map(|point| [point[first].value(), point[second].value()])
}
