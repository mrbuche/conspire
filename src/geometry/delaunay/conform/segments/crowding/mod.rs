#[cfg(test)]
mod test;

use super::{Delaunay, INSIDE, Piece};
use crate::{hash::FxHashMap, math::Tensor};
use core::array::from_fn;

/// The pieces of segments that are not edges of tetrahedra, or that have a node inside their
/// diametral spheres, kept from one insertion to the next.
///
/// Whether a piece is one of them depends only on the tetrahedra that have it as an edge, so an
/// insertion changes it only for the pieces of the tetrahedra that it replaces and makes, and
/// each piece keeps a count of the tetrahedra that are around it and of those that crowd it.
pub(super) struct Crowding {
    /// Where each piece is, by its two nodes in increasing order.
    index: FxHashMap<[usize; 2], usize>,
    /// For each piece, the finite tetrahedra that have it as an edge.
    edges: Vec<u32>,
    /// For each piece, those of them with a node of the other two strictly inside its sphere.
    crowded: Vec<u32>,
}

fn sorted([a, b]: [usize; 2]) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

impl Delaunay<3> {
    /// The edges of a tetrahedron with the nodes of the other two, all in increasing order.
    fn edges_with_others(&self, element: usize) -> [[usize; 4]; 6] {
        let mut nodes: [usize; 4] = from_fn(|slot| self.nodes(element)[slot]);
        nodes.sort_unstable();
        [
            [0, 1, 2, 3],
            [0, 2, 1, 3],
            [0, 3, 1, 2],
            [1, 2, 0, 3],
            [1, 3, 0, 2],
            [2, 3, 0, 1],
        ]
        .map(|slots| slots.map(|slot| nodes[slot]))
    }
    /// Whether either of two nodes is strictly inside the diametral sphere of an edge.
    fn encroaches(&self, [a, b, c, d]: [usize; 4]) -> bool {
        let length = (&self.points[a] - &self.points[b]).norm_squared();
        [c, d].into_iter().any(|apex| {
            let from_a = &self.points[a] - &self.points[apex];
            let from_b = &self.points[b] - &self.points[apex];
            from_a * from_b < length * -INSIDE
        })
    }
}

impl Crowding {
    /// What the tetrahedra make of the pieces, counted from all of them.
    pub(super) fn new(delaunay: &Delaunay<3>, pieces: &[Piece]) -> Self {
        let mut crowding = Self {
            index: pieces
                .iter()
                .enumerate()
                .map(|(index, piece)| (sorted(piece.ends), index))
                .collect(),
            edges: vec![0; pieces.len()],
            crowded: vec![0; pieces.len()],
        };
        (0..delaunay.len()).for_each(|element| crowding.count(delaunay, element, true));
        crowding
    }
    /// Counts a tetrahedron in, or out if it is going to be replaced.
    fn count(&mut self, delaunay: &Delaunay<3>, element: usize, enter: bool) {
        if !delaunay.is_finite(element) {
            return;
        }
        delaunay
            .edges_with_others(element)
            .into_iter()
            .for_each(|nodes @ [a, b, ..]| {
                if let Some(&index) = self.index.get(&[a, b]) {
                    let step = |count: &mut u32| {
                        if enter { *count += 1 } else { *count -= 1 }
                    };
                    step(&mut self.edges[index]);
                    if delaunay.encroaches(nodes) {
                        step(&mut self.crowded[index])
                    }
                }
            })
    }
    /// Counts out the tetrahedra that an insertion is about to replace.
    pub(super) fn leave(&mut self, delaunay: &Delaunay<3>, elements: &[usize]) {
        elements
            .iter()
            .for_each(|&element| self.count(delaunay, element, false))
    }
    /// Counts in the tetrahedra that an insertion has made.
    pub(super) fn enter(&mut self, delaunay: &Delaunay<3>, elements: &[usize]) {
        elements
            .iter()
            .for_each(|&element| self.count(delaunay, element, true))
    }
    /// Replaces a piece with the parts of it either side of a node that is added, the first in
    /// its place and the second after the others, once the tetrahedra around it have left.
    pub(super) fn split(&mut self, index: usize, [a, b]: [usize; 2], node: usize) {
        debug_assert_eq!((self.edges[index], self.crowded[index]), (0, 0));
        self.index.remove(&sorted([a, b]));
        self.index.insert(sorted([a, node]), index);
        self.index.insert(sorted([b, node]), self.edges.len());
        self.edges.push(0);
        self.crowded.push(0);
    }
    /// The pieces that are not edges, in increasing order.
    pub(super) fn missing(&self) -> Vec<usize> {
        (0..self.edges.len())
            .filter(|&index| self.edges[index] == 0)
            .collect()
    }
    /// Where the piece with two nodes as its ends is.
    pub(super) fn piece(&self, ends: [usize; 2]) -> Option<usize> {
        self.index.get(&sorted(ends)).copied()
    }
    /// The pieces that are not edges, or that have a node inside their diametral spheres, in
    /// increasing order.
    pub(super) fn bad(&self) -> Vec<usize> {
        (0..self.edges.len())
            .filter(|&index| self.edges[index] == 0 || self.crowded[index] > 0)
            .collect()
    }
}
