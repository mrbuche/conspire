#[cfg(test)]
mod test;

use super::super::super::{Delaunay, insert::Cavity};
use crate::{
    geometry::Coordinate,
    hash::FxHashSet,
    math::{CrossProduct, Quantity, Tensor},
    units::Length,
};
use core::array::from_fn;

impl Delaunay<3> {
    /// The size at each node, which is the mean length of the edges of walls that meet at it, and
    /// zero for a node that is not of a wall.
    pub(super) fn nodal_sizes(&self, walls: &FxHashSet<[usize; 3]>) -> Vec<Quantity<Length>> {
        let mut edges: Vec<[usize; 2]> = walls
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [a, c]])
            .collect();
        edges.sort_unstable();
        edges.dedup();
        let mut sums = vec![Quantity::<Length>::default(); self.points.len()];
        let mut counts = vec![0_usize; self.points.len()];
        edges.iter().for_each(|&[a, b]| {
            let length = (&self.points[a] - &self.points[b]).norm();
            [a, b].into_iter().for_each(|node| {
                sums[node] += &length;
                counts[node] += 1;
            })
        });
        sums.into_iter()
            .zip(counts)
            .map(|(sum, count)| sum / count.max(1) as f64)
            .collect()
    }
    /// The size within a tetrahedron, which is the mean of those at its nodes that have one.
    pub(super) fn size_of(&self, element: usize, sizes: &[Quantity<Length>]) -> Quantity<Length> {
        let known = self
            .nodes(element)
            .iter()
            .map(|&node| sizes[node])
            .filter(|&size| size > Quantity::default())
            .collect::<Vec<_>>();
        known.iter().sum::<Quantity<_>>() / known.len().max(1) as f64
    }
    /// The size at a point, interpolated between the nodes that have one of the tetrahedron that
    /// holds it, which is among those that adding it as the node `node` replaces.
    pub(super) fn size_at(
        &self,
        cavity: &Cavity,
        node: usize,
        point: &Coordinate<3>,
        sizes: &[Quantity<Length>],
    ) -> Quantity<Length> {
        let holder = cavity
            .simplices
            .iter()
            .copied()
            .find(|&simplex| {
                let nodes = self.nodes(simplex);
                let turn = self.orientation(simplex, 0, nodes[0], &self.points[nodes[0]]);
                (0..4).all(|slot| self.orientation(simplex, slot, node, point) != turn.reverse())
            })
            .expect("the point is not in what it replaces");
        let nodes = self.nodes(holder);
        let volumes: [_; 4] = from_fn(|slot| {
            if sizes[nodes[slot]] > Quantity::default() {
                let mut corners = from_fn(|other| &self.points[nodes[other]]);
                corners[slot] = point;
                let [a, b, c, d] = corners;
                ((b - a).cross(c - a) * (d - a)).abs()
            } else {
                Quantity::default()
            }
        });
        let total = volumes.iter().sum();
        if total > Quantity::default() {
            nodes
                .iter()
                .zip(volumes)
                .map(|(&node, volume)| sizes[node] * volume.ratio(total).value())
                .sum()
        } else {
            self.size_of(holder, sizes)
        }
    }
}
