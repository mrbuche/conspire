#[cfg(test)]
mod test;

mod edges;
mod splitter;

pub(super) use self::splitter::Splitter;

use self::edges::Edges;
use super::{Boundary, Constraints, Delaunay};
use crate::{
    geometry::{
        delaunay::DelaunayError,
        mesh::{RepairReport, Watertight},
    },
    math::{Quantity, Tensor},
    units::Length,
};
use core::mem::take;

/// What [`Delaunay::conform`] did, which [`Delaunay::conforming_mesh`] and
/// [`Delaunay::refined_mesh`] also report.
///
/// A segment is made up once it is a chain of edges of tetrahedra. None is left left unrecovered
/// unless the limit on points was reached or no point could be be added. There is a repair only
/// where a mesh was made and had inverted or flat tetrahedra.
#[derive(Debug, PartialEq)]
pub struct ConformReport {
    /// The number of points added.
    pub added: usize,
    /// The segments of the surface that are not made up, by their nodes in increasing order.
    pub unrecovered: Vec<[usize; 2]>,
    /// The length of the shortest part that any segment was left in.
    pub shortest: Quantity<Length>,
    /// What was done to the inverted and flat tetrahedra of the mesh.
    pub repair: Option<RepairReport>,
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
    /// or until the limit on points is reached, where node `i` of the surface is point `i`.[^1]
    ///
    /// A segment is an edge between two [facets](super::Conformity). A part of one that is not an
    /// edge is split at its midpoint, unless one of its ends and not the other is a corner where
    /// segments meet at less than a right angle, where it is split at a distance from that corner
    /// that is a power of two, so that the parts around the corner do not go on being split
    /// because of each other.[^2] The facets are not recovered.
    ///
    /// Elements are renumbered, and the new points follow the others. Each is taken to be exactly
    /// on its segment by every later decision of which side of a plane it is on, though its
    /// coordinates, which are rounded, need not be, and the lengths that decide what is split
    /// are those of the rounded coordinates.[^3] Points that an earlier call added are the ends
    /// of parts that this one goes on from.
    ///
    /// # Panics
    ///
    /// Panics if the points do not begin with the nodes of the surface.
    ///
    /// [^1]: J. R. Shewchuk, [Proc. 14th Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
    /// [^2]: J. Ruppert, [J. Algorithms **18**, 548 (1995)](https://doi.org/10.1006/jagm.1995.1021).
    /// [^3]: L. Diazzi, D. Panozzo, A. Vaxman and M. Attene, [ACM Trans. Graph. **42**, 181 (2023)](https://doi.org/10.1145/3618352).
    pub fn conform(
        &mut self,
        surface: &Watertight,
        boundary: Boundary,
        points: usize,
    ) -> Result<ConformReport, DelaunayError> {
        if boundary == Boundary::Features {
            return Err(DelaunayError::Unsupported);
        }
        self.assert_begins_with(surface);
        let constraints = Constraints::of(surface.faces(), surface.mesh().coordinates());
        let splits = self.grouped_splits();
        let mut pieces = Vec::new();
        constraints.segments.iter().for_each(|&segment| {
            let ends: Vec<usize> = [segment[0]]
                .into_iter()
                .chain(splits.get(&segment).into_iter().flatten().copied())
                .chain([segment[1]])
                .collect();
            pieces.extend(ends.windows(2).map(|ends| Piece {
                ends: [ends[0], ends[1]],
                segment,
            }))
        });
        let added = self.split_pieces(&mut pieces, points);
        let mut unrecovered = self
            .missing_pieces(&pieces)
            .into_iter()
            .map(|index| pieces[index].segment)
            .collect::<Vec<_>>();
        unrecovered.sort_unstable();
        unrecovered.dedup();
        let shortest = pieces
            .iter()
            .map(|piece| {
                let [a, b] = piece.ends;
                (&self.points[a] - &self.points[b]).norm()
            })
            .fold(Quantity::new(f64::INFINITY), |shortest, length| {
                if length < shortest { length } else { shortest }
            });
        Ok(ConformReport {
            added,
            unrecovered,
            shortest,
            repair: None,
        })
    }
    /// Splits the pieces that are not edges, in rounds, returning the number of points added.
    pub(super) fn split_pieces(&mut self, pieces: &mut Vec<Piece>, points: usize) -> usize {
        let mut added = 0;
        let mut splitter = Splitter::new(self, take(pieces));
        loop {
            let before = added;
            #[cfg(test)]
            assert_eq!(
                splitter.missing(),
                Edges::new(self, &splitter.pieces).missing()
            );
            for index in splitter.missing() {
                if added == points {
                    break;
                }
                added += usize::from(splitter.split(self, index).is_some());
            }
            if added == before {
                if added > 0 {
                    self.put_finite_first();
                }
                *pieces = splitter.pieces;
                return added;
            }
        }
    }
    /// The pieces that are not edges, in increasing order.
    fn missing_pieces(&self, pieces: &[Piece]) -> Vec<usize> {
        Edges::new(self, pieces).missing()
    }
}
