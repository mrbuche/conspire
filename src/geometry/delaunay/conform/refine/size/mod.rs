#[cfg(test)]
mod test;

use super::super::super::{Delaunay, face, insert::Cavity};
use crate::{
    geometry::Coordinate,
    hash::FxHashSet,
    math::{CrossProduct, Quantity, Tensor},
    units::Length,
};
use core::array::from_fn;

/// The most steps taken in looking for the tetrahedron that holds a point, since a walk need not
/// end where the triangulation is not Delaunay.
const STEPS: usize = 64;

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
    /// Whether a point, to be the node `node`, is beyond no face of a tetrahedron, and otherwise
    /// the slot of the first face that it is beyond.
    fn beyond(&self, simplex: usize, node: usize, point: &Coordinate<3>) -> Option<usize> {
        let nodes = self.nodes(simplex);
        let turn = self.orientation(simplex, 0, nodes[0], &self.points[nodes[0]]);
        (0..4).find(|&slot| self.orientation(simplex, slot, node, point) == turn.reverse())
    }
    /// The tetrahedron that holds a point, if it is walked to from another without crossing a wall
    /// or leaving the hull, in no more than [`STEPS`] steps.
    pub(super) fn holder(
        &self,
        start: usize,
        node: usize,
        point: &Coordinate<3>,
        walls: &FxHashSet<[usize; 3]>,
    ) -> Option<usize> {
        let mut current = start;
        for _ in 0..STEPS {
            let Some(slot) = self.beyond(current, node, point) else {
                return Some(current);
            };
            if walls.contains(&face(self.nodes(current), slot)) {
                return None;
            }
            current = self.neighbors(current)[slot];
            self.infinite(current).is_none().then_some(())?;
        }
        None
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
            .find(|&simplex| self.beyond(simplex, node, point).is_none())
            .expect("the point is not in what it replaces");
        self.size_in(holder, point, sizes)
    }
    /// The size at a point, interpolated between the nodes of the tetrahedron that holds it that
    /// have one.
    pub(super) fn size_in(
        &self,
        holder: usize,
        point: &Coordinate<3>,
        sizes: &[Quantity<Length>],
    ) -> Quantity<Length> {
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
