#[cfg(test)]
mod test;

use super::{Delaunay, Piece};
use crate::hash::FxHashMap;
use core::array::from_fn;

/// The pieces of segments that are edges of tetrahedra, kept from one insertion to the next.
///
/// Whether a piece is one depends only on the tetrahedra that have it as an edge, so an insertion
/// changes it only for the pieces of the tetrahedra that it replaces and makes, and each piece
/// keeps a count of the tetrahedra that are around it.
pub(super) struct Edges {
    /// Where each piece is, by its two nodes in increasing order.
    index: FxHashMap<[usize; 2], usize>,
    /// For each piece, the finite tetrahedra that have it as an edge.
    around: Vec<u32>,
}

fn sorted([a, b]: [usize; 2]) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

impl Delaunay<3> {
    /// The edges of a tetrahedron, each with its nodes in increasing order.
    fn edges(&self, element: usize) -> [[usize; 2]; 6] {
        let mut nodes: [usize; 4] = from_fn(|slot| self.nodes(element)[slot]);
        nodes.sort_unstable();
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]].map(|slots| slots.map(|slot| nodes[slot]))
    }
}

impl Edges {
    /// What the tetrahedra make of the pieces, counted from all of them.
    pub(super) fn new(delaunay: &Delaunay<3>, pieces: &[Piece]) -> Self {
        let mut edges = Self {
            index: pieces
                .iter()
                .enumerate()
                .map(|(index, piece)| (sorted(piece.ends), index))
                .collect(),
            around: vec![0; pieces.len()],
        };
        (0..delaunay.len()).for_each(|element| edges.count(delaunay, element, true));
        edges
    }
    /// Counts a tetrahedron in, or out if it is going to be replaced.
    fn count(&mut self, delaunay: &Delaunay<3>, element: usize, enter: bool) {
        if !delaunay.is_finite(element) {
            return;
        }
        delaunay.edges(element).into_iter().for_each(|edge| {
            if let Some(&index) = self.index.get(&edge) {
                if enter {
                    self.around[index] += 1
                } else {
                    self.around[index] -= 1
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
        debug_assert_eq!(self.around[index], 0);
        self.index.remove(&sorted([a, b]));
        self.index.insert(sorted([a, node]), index);
        self.index.insert(sorted([b, node]), self.around.len());
        self.around.push(0);
    }
    /// Where the piece with two nodes as its ends is.
    pub(super) fn piece(&self, ends: [usize; 2]) -> Option<usize> {
        self.index.get(&sorted(ends)).copied()
    }
    /// The pieces that are not edges, in increasing order.
    pub(super) fn missing(&self) -> Vec<usize> {
        (0..self.around.len())
            .filter(|&index| self.around[index] == 0)
            .collect()
    }
}
