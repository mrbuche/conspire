#[cfg(test)]
mod test;

use super::{
    adjacency::Tetrahedra,
    change::{Change, MARGIN, POSITIVE, is_worst, orientation},
    dihedral::smallest,
    size::{Bounds, Caps},
};
use crate::{geometry::Coordinates, math::Quantity, units::Angle};
use core::cell::OnceCell;
use core::cmp::Ordering;

/// The most tetrahedra that can be around an edge that is removed.
pub(super) const MAX_RING: usize = 7;

impl Tetrahedra {
    /// The removal of an edge, with tetrahedra on the best triangulation of the nodes around it put
    /// in place of those around it, if one is better, tried only from the worst of those.
    ///
    /// The best triangulation is found by dynamic programming over the triangles on the nodes in
    /// order around the edge, as for the triangulation of a polygon.[^1]
    ///
    /// [^1]: G. T. Klincsek, [Ann. Discrete Math. **9**, 121 (1980)](https://doi.org/10.1016/S0167-5060(08)70044-X).
    pub(super) fn remove_edge(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        slot: usize,
        edge: [usize; 2],
        bounds: Bounds,
    ) -> Option<Change> {
        let ring = self.ring(slot, edge, MAX_RING)?;
        if !is_worst(angles, slot, &ring) {
            return None;
        }
        let way = self.way(points, &ring)?;
        let nodes = self.ring_nodes(&ring, edge)?;
        let count = nodes.len();
        let invalid = self.any_invalid(points, &ring);
        let turn = if invalid {
            if is_even(self.nodes(ring[0]), [edge[0], edge[1], nodes[0], nodes[1]]) {
                POSITIVE
            } else {
                POSITIVE.reverse()
            }
        } else {
            orientation(points, [edge[0], edge[1], nodes[0], nodes[1]])
        };
        if !invalid
            && (1..count).any(|index| {
                let next = nodes[(index + 1) % count];
                orientation(points, [edge[0], edge[1], nodes[index], next]) != turn
            })
        {
            return None;
        }
        let before = ring
            .iter()
            .map(|&member| angles[member])
            .fold(Angle::radians(f64::INFINITY), Quantity::min);
        let bar = before + MARGIN;
        let caps = OnceCell::new();
        let caps = || *caps.get_or_init(|| self.caps(points, &ring, bounds));
        let mut best = [[Angle::radians(f64::INFINITY); MAX_RING]; MAX_RING];
        let mut split = [[0; MAX_RING]; MAX_RING];
        for width in 2..count {
            for first in 0..count - width {
                let last = first + width;
                let mut top = bar;
                for middle in first + 1..last {
                    let around = Quantity::min(best[first][middle], best[middle][last]);
                    if around <= top {
                        continue;
                    }
                    let corners = [nodes[first], nodes[middle], nodes[last]];
                    let value =
                        Quantity::min(around, triangle(points, turn, corners, edge, top, &caps));
                    if value > top {
                        top = value;
                        split[first][last] = middle;
                    }
                }
                best[first][last] = top;
            }
        }
        let after = best[0][count - 1];
        if after <= bar {
            return None;
        }
        let mut new = Vec::with_capacity(2 * (count - 2));
        let mut pending = vec![(0, count - 1)];
        while let Some((first, last)) = pending.pop() {
            if last > first + 1 {
                let middle = split[first][last];
                let [a, b, c] = [first, middle, last].map(|index| nodes[index]);
                let (mut with_1, mut with_0) = ([a, b, c, edge[1]], [a, c, b, edge[0]]);
                if way != turn {
                    with_1.swap(0, 1);
                    with_0.swap(0, 1);
                }
                new.push(with_1);
                new.push(with_0);
                pending.push((first, middle));
                pending.push((middle, last));
            }
        }
        if invalid && !self.fits(&ring, &new) {
            return None;
        }
        Some(Change {
            old: ring,
            new,
            gain: after - before,
        })
    }
}

/// Whether an even number of swaps takes the nodes of a tetrahedron to another order of them.
fn is_even(nodes: [usize; 4], mut order: [usize; 4]) -> bool {
    let mut even = true;
    for (slot, node) in nodes.into_iter().enumerate() {
        if let Some(found) = (slot..4).find(|&found| order[found] == node)
            && found != slot
        {
            order.swap(slot, found);
            even = !even;
        }
    }
    even
}

/// The smaller of the smallest dihedral angles of the two tetrahedra on a triangle of nodes
/// around an edge, one with each end of it, or negative infinity if either is not turned the way
/// that the tetrahedra around the edge are.
fn triangle(
    points: &Coordinates<3>,
    way: Ordering,
    [a, b, c]: [usize; 3],
    [edge_0, edge_1]: [usize; 2],
    bar: Quantity<Angle>,
    caps: &impl Fn() -> Caps,
) -> Quantity<Angle> {
    let (with_1, with_0) = ([a, b, c, edge_1], [a, c, b, edge_0]);
    if orientation(points, with_1) != way || orientation(points, with_0) != way {
        return Angle::radians(f64::NEG_INFINITY);
    }
    let invalid = Angle::radians(f64::NEG_INFINITY);
    let first = smallest(with_1.map(|node| &points[node]));
    if first <= bar {
        return invalid;
    }
    let second = smallest(with_0.map(|node| &points[node]));
    if second <= bar {
        return invalid;
    }
    let caps = caps();
    if !caps.admits(with_1.map(|node| &points[node]))
        || !caps.admits(with_0.map(|node| &points[node]))
    {
        return invalid;
    }
    Quantity::min(first, second)
}
