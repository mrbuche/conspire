#[cfg(test)]
mod test;

use crate::{geometry::Coordinates, math::Tensor};
use core::{array::from_fn, cmp::Reverse};

/// The order to insert points in: random rounds, each about twice as large as the one before,[^1]
/// and along a Hilbert curve within each round, so that each point is near the one before it.
///
/// If the extent of the points is not finite, because a difference of coordinates overflows, all
/// points fall in one cell of the curve and the order within a round is that of the indices. The
/// triangulation is the same, only slower to build.
///
/// [^1]: N. Amenta, S. Choi and G. Rote, [Proc. 19th Symp. Comput. Geom., 211 (2003)](https://doi.org/10.1145/777792.777824).
pub(super) fn insertion_order<const D: usize>(points: &Coordinates<D>) -> Vec<usize> {
    let along = |point: usize, axis: usize| points[point][axis].value();
    let low: [f64; D] = from_fn(|axis| {
        (0..points.len())
            .map(|point| along(point, axis))
            .fold(f64::INFINITY, f64::min)
    });
    let extent = (0..D)
        .flat_map(|axis| (0..points.len()).map(move |point| along(point, axis) - low[axis]))
        .fold(0.0, f64::max);
    let bits = (u64::BITS - 1) / D as u32;
    let scale = ((1u64 << bits) - 1) as f64 / extent;
    let mut keys: Vec<(Reverse<u32>, u64, usize)> = (0..points.len())
        .map(|point| {
            let cell = from_fn(|axis| ((along(point, axis) - low[axis]) * scale) as u32);
            (Reverse(round(point)), hilbert::<D>(cell, bits), point)
        })
        .collect();
    keys.sort_unstable();
    keys.into_iter().map(|(_, _, point)| point).collect()
}

/// The round of a point: zero for half of them, one for a quarter, and so on, with higher rounds
/// inserted first. It comes from scrambling the index, so that the order is always the same.
fn round(point: usize) -> u32 {
    let mut bits = (point as u64).wrapping_add(0x9e3779b97f4a7c15);
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
    (bits ^ (bits >> 31)).trailing_zeros()
}

/// How far along the Hilbert curve a cell is, in a grid of `2^bits` cells along each axis.[^1]
///
/// [^1]: J. Skilling, [AIP Conf. Proc. **707**, 381 (2004)](https://doi.org/10.1063/1.1751381).
fn hilbert<const D: usize>(mut cell: [u32; D], bits: u32) -> u64 {
    let levels = || (1..bits).rev().map(|bit| 1u32 << bit);
    levels().for_each(|level| {
        (0..D).for_each(|axis| {
            if cell[axis] & level != 0 {
                cell[0] ^= level - 1
            } else {
                let swapped = (cell[0] ^ cell[axis]) & (level - 1);
                cell[0] ^= swapped;
                cell[axis] ^= swapped
            }
        })
    });
    (1..D).for_each(|axis| cell[axis] ^= cell[axis - 1]);
    let flip = levels()
        .filter(|level| cell[D - 1] & level != 0)
        .fold(0, |flip, level| flip ^ (level - 1));
    cell.iter_mut().for_each(|index| *index ^= flip);
    (0..bits)
        .rev()
        .flat_map(|bit| cell.iter().map(move |index| u64::from((index >> bit) & 1)))
        .fold(0, |key, bit| key << 1 | bit)
}
