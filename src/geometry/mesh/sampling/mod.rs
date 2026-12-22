#[cfg(test)]
mod test;

use crate::{
    geometry::{Coordinate, mesh::Mesh},
    math::{Quantity, Tensor, random::Rng},
    units::Length,
};
use core::array::from_fn;
use std::collections::{HashMap, HashSet};

struct Packing<'a, const D: usize> {
    spacing: Quantity<Length>,
    cells: HashMap<[i64; D], Vec<&'a Coordinate<D>>>,
}

impl<'a, const D: usize> Packing<'a, D> {
    fn key(&self, point: &Coordinate<D>) -> [i64; D] {
        from_fn(|k| point[k].ratio(self.spacing).value().floor() as i64)
    }
    fn is_free(&self, point: &Coordinate<D>) -> bool {
        let key = self.key(point);
        (0..3usize.pow(D as u32)).all(|offset| {
            let neighbor: [i64; D] =
                from_fn(|k| key[k] + (offset / 3usize.pow(k as u32) % 3) as i64 - 1);
            self.cells.get(&neighbor).is_none_or(|others| {
                others
                    .iter()
                    .all(|&other| (point - other).norm_squared() >= self.spacing * self.spacing)
            })
        })
    }
    fn insert(&mut self, point: &'a Coordinate<D>) {
        self.cells.entry(self.key(point)).or_default().push(point);
    }
}

impl<const D: usize> Mesh<D> {
    /// Nodes forming a maximal random packing with hard-sphere diameter `spacing`.[^1][^2]
    ///
    /// Boundary nodes are sampled first, then the remaining nodes. Every node
    /// is left within `spacing` of a sampled node, and the boundary nodes are
    /// left within `spacing` of a sampled boundary node. The `seed` makes the
    /// sampling deterministic.
    ///
    /// [^1]: R. L. Cook, [ACM Trans. Graph. **5**, 51 (1986)](https://doi.org/10.1145/7529.8927).
    /// [^2]: J. E. Bishop, M. R. Tupek, and J. J. Koester, [Comput. Methods Appl. Mech. Eng. **432**, 117459 (2024)](https://doi.org/10.1016/j.cma.2024.117459).
    pub fn sample(&self, spacing: Quantity<Length>, seed: u64) -> Vec<usize> {
        assert!(
            spacing > Quantity::new(0.0),
            "Sampling spacing must be positive."
        );
        let points = self.coordinates();
        let on_boundary: HashSet<usize> = self.exterior_faces().into_iter().flatten().collect();
        let mut boundary: Vec<usize> = on_boundary.iter().copied().collect();
        let mut interior: Vec<usize> = (0..self.number_of_nodes())
            .filter(|&node| {
                !self.node_element_connectivity()[node].is_empty() && !on_boundary.contains(&node)
            })
            .collect();
        boundary.sort_unstable();
        let mut rng = Rng::new(seed);
        rng.shuffle(&mut boundary);
        rng.shuffle(&mut interior);
        let mut packing = Packing {
            spacing,
            cells: HashMap::new(),
        };
        boundary
            .into_iter()
            .chain(interior)
            .filter(|&node| {
                let free = packing.is_free(&points[node]);
                if free {
                    packing.insert(&points[node]);
                }
                free
            })
            .collect()
    }
}
