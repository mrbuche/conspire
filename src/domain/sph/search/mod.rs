#[cfg(test)]
mod test;

use crate::{
    math::{FxHashMap, Quantity, Tensor},
    mechanics::ReferenceCoordinate,
    units::Length,
};

/// The particles within the support radius of each particle, found with a grid of cells.
///
/// A particle is a neighbor of another when it is closer than the support radius, which is the
/// distance where a kernel vanishes, and it is not the other particle itself. The neighbors of
/// each particle are in the order of the particles, so the result does not depend on the cells.
///
/// The cells are cubes of the support radius, so the neighbors of a particle are in its cell and
/// the 26 cells around it, and the cost is that of the neighbors found and not of all the pairs.
pub fn neighbors(coordinates: &[ReferenceCoordinate], radius: Quantity<Length>) -> Vec<Vec<usize>> {
    let mut cells = FxHashMap::<[i64; 3], Vec<usize>>::default();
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
            let [i, j, k] = cell(coordinate, radius);
            let mut found: Vec<usize> = (i - 1..=i + 1)
                .flat_map(|i| {
                    (j - 1..=j + 1).flat_map(move |j| (k - 1..=k + 1).map(move |k| [i, j, k]))
                })
                .filter_map(|neighbor_cell| cells.get(&neighbor_cell))
                .flatten()
                .copied()
                .filter(|&other| {
                    other != particle
                        && (&coordinates[other] - coordinate)
                            .norm()
                            .ratio(radius)
                            .value()
                            < 1.0
                })
                .collect();
            found.sort_unstable();
            found
        })
        .collect()
}

fn cell(coordinate: &ReferenceCoordinate, radius: Quantity<Length>) -> [i64; 3] {
    [0, 1, 2].map(|axis| coordinate[axis].ratio(radius).value().floor() as i64)
}
