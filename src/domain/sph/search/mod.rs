#[cfg(test)]
mod test;

use crate::{
    math::{FxHashMap, Quantity, Tensor},
    mechanics::ReferenceCoordinate,
    units::Length,
};
use core::array::from_fn;

/// The particles within the support radius of each particle, found with a grid of cells.
///
/// A particle is a neighbor of another when it is closer than the support radius, which is the
/// distance where a kernel vanishes, and it is not the other particle itself. The neighbors of
/// each particle are in the order of the particles, so the result does not depend on the cells.
///
/// The cells are cubes of the support radius, so the neighbors of a particle are in its cell and
/// the $`3^D-1`$ cells around it, which are 26 in three dimensions and 8 in two, and the cost is
/// that of the neighbors found and not of all the pairs.
pub fn neighbors<const D: usize>(
    coordinates: &[ReferenceCoordinate<D>],
    radius: Quantity<Length>,
) -> Vec<Vec<usize>> {
    let around: Vec<[i64; D]> = (0..3_usize.pow(D as u32))
        .map(|n| from_fn(|axis| (n / 3_usize.pow(axis as u32) % 3) as i64 - 1))
        .collect();
    let mut cells = FxHashMap::<[i64; D], Vec<usize>>::default();
    coordinates
        .iter()
        .enumerate()
        .for_each(|(particle, coordinate)| {
            cells
                .entry(cell(coordinate, radius))
                .or_default()
                .push(particle)
        });
    coordinates
        .iter()
        .enumerate()
        .map(|(particle, coordinate)| {
            let own = cell(coordinate, radius);
            let mut found: Vec<usize> = around
                .iter()
                .filter_map(|step| cells.get(&from_fn(|axis| own[axis] + step[axis])))
                .flatten()
                .copied()
                .filter(|&other| {
                    other != particle && (&coordinates[other] - coordinate).norm() < radius
                })
                .collect();
            found.sort_unstable();
            found
        })
        .collect()
}

fn cell<const D: usize>(coordinate: &ReferenceCoordinate<D>, radius: Quantity<Length>) -> [i64; D] {
    from_fn(|axis| coordinate[axis].ratio(radius).value().floor() as i64)
}
