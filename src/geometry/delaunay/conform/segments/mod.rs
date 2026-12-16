#[cfg(test)]
mod test;

use super::{Constraints, Delaunay};
use crate::{
    geometry::mesh::Watertight,
    hash::FxHashMap,
    math::{Tensor, TensorVec},
};
use core::array::from_fn;

/// How far inside the diametral sphere of a piece a point has to be to split it, as the square of
/// the distance from the sphere against the square of the length, so that a point on the sphere,
/// as at a right angle, is not moved inside by rounding.
const INSIDE: f64 = 1e-12;

/// What [`Delaunay::conform`] did.
#[derive(Debug, PartialEq)]
pub struct ConformReport {
    /// The number of points added.
    pub added: usize,
    /// The segments of the surface that are not made up of edges of tetrahedra whose diametral
    /// spheres have no point inside them, by their nodes in increasing order, which there are
    /// none of unless the limit on points was reached or no point could be added.
    pub unrecovered: Vec<[usize; 2]>,
}

/// A part of a segment.
pub(super) struct Piece {
    /// Its two nodes.
    pub(super) ends: [usize; 2],
    /// The nodes of the segment that it is a part of.
    pub(super) segment: [usize; 2],
}

impl Delaunay<3> {
    /// Adds points on the segments of the surface until each is made up of edges of tetrahedra,
    /// with no point inside the diametral sphere of any of them, or until the limit on points
    /// is reached, where node `i` of the surface is point `i`.[^1]
    ///
    /// A segment is an edge between two [facets](super::Conformity). A part of one that is not an
    /// edge, or that has a point inside its sphere, is split at its midpoint. The facets are
    /// not recovered.
    ///
    /// Where segments meet at a small angle, their parts can go on encroaching each other, so that
    /// only the limit ends it. Elements are renumbered, and the new points follow the others.
    ///
    /// [^1]: J. R. Shewchuk, [Proc. 14th Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
    ///
    /// # Panics
    ///
    /// If the points do not begin with the nodes of the surface.
    pub fn conform(&mut self, surface: &Watertight, points: usize) -> ConformReport {
        self.assert_begins_with(surface);
        let constraints = Constraints::of(surface.faces(), surface.mesh().coordinates());
        let mut pieces = constraints
            .segments
            .iter()
            .map(|&segment| Piece {
                ends: segment,
                segment,
            })
            .collect::<Vec<_>>();
        let added = self.split_pieces(&mut pieces, points);
        let mut unrecovered = self
            .encroached_pieces(&pieces)
            .into_iter()
            .map(|index| pieces[index].segment)
            .collect::<Vec<_>>();
        unrecovered.sort_unstable();
        unrecovered.dedup();
        ConformReport { added, unrecovered }
    }
    /// Splits the pieces that are encroached, in rounds, returning the number of points added.
    pub(super) fn split_pieces(&mut self, pieces: &mut Vec<Piece>, points: usize) -> usize {
        let mut added = 0;
        loop {
            let before = added;
            let mut hint = 0;
            for index in self.encroached_pieces(pieces) {
                if added == points {
                    break;
                }
                let [a, b] = pieces[index].ends;
                let node = self.points.len();
                let middle = (&self.points[a] + &self.points[b]) * 0.5;
                self.points.push(middle);
                match self.add(node, hint) {
                    Ok(simplex) => {
                        hint = simplex;
                        added += 1;
                        pieces[index].ends = [a, node];
                        let segment = pieces[index].segment;
                        pieces.push(Piece {
                            ends: [b, node],
                            segment,
                        })
                    }
                    Err(_) => {
                        self.points.swap_remove(node);
                    }
                }
            }
            if added == before {
                return added;
            }
            self.put_finite_first();
        }
    }
    /// The pieces that are not edges, or that have a point inside their diametral spheres, in
    /// increasing order.
    ///
    /// A point is inside the sphere of an edge only if one of the nodes of the tetrahedra around it
    /// is, so only those are looked at.
    fn encroached_pieces(&self, pieces: &[Piece]) -> Vec<usize> {
        let indices = pieces
            .iter()
            .enumerate()
            .map(|(index, piece)| {
                let [a, b] = piece.ends;
                ([a.min(b), a.max(b)], index)
            })
            .collect::<FxHashMap<_, _>>();
        let mut edge = vec![false; pieces.len()];
        let mut occupied = vec![false; pieces.len()];
        (0..self.elements).for_each(|element| {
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
            .into_iter()
            .for_each(|slots| {
                let [a, b, c, d] = slots.map(|slot| nodes[slot]);
                if let Some(&index) = indices.get(&[a, b]) {
                    edge[index] = true;
                    occupied[index] |= [c, d].into_iter().any(|apex| {
                        let from_a = &self.points[a] - &self.points[apex];
                        let from_b = &self.points[b] - &self.points[apex];
                        let length = (&self.points[a] - &self.points[b]).norm_squared();
                        from_a * from_b < length * -INSIDE
                    });
                }
            })
        });
        (0..pieces.len())
            .filter(|&index| !edge[index] || occupied[index])
            .collect()
    }
}
