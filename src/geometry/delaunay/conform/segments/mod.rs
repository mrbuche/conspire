#[cfg(test)]
mod test;

mod crowding;

use self::crowding::Crowding;
use super::{super::Split, Boundary, Constraints, Delaunay};
use crate::{
    geometry::{Coordinate, Coordinates, delaunay::DelaunayError, mesh::Watertight},
    hash::{FxHashMap, FxHashSet},
    math::{Quantity, Tensor},
    units::Length,
};
use core::mem::take;

/// How far inside the diametral sphere of a piece a point has to be to split it, as the square of
/// the distance from the sphere against the square of the length, so that a point on the sphere,
/// as at a right angle, is not moved inside by rounding.
pub(super) const INSIDE: f64 = 1e-12;

/// How far the cosine of the angle between two segments has to be above zero for their corner to
/// be sharp, so that rounding does not make a right angle sharp.
const SHARP: f64 = 1e-12;

/// What [`Delaunay::conform`] did.
#[derive(Debug, PartialEq)]
pub struct ConformReport {
    /// The number of points added.
    pub added: usize,
    /// The segments of the surface that are not made up of edges of tetrahedra whose diametral
    /// spheres have no point inside them, by their nodes in increasing order, which there are
    /// none of unless the limit on points was reached or no point could be added.
    pub unrecovered: Vec<[usize; 2]>,
    /// The length of the shortest part that any segment was left in.
    pub shortest: Quantity<Length>,
}

/// The nodes where two of the segments meet at less than a right angle.
fn sharp_corners(pieces: &[Piece], points: &Coordinates<3>) -> FxHashSet<usize> {
    let mut meeting: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    pieces
        .iter()
        .map(|piece| piece.segment)
        .collect::<FxHashSet<_>>()
        .into_iter()
        .for_each(|[a, b]| {
            meeting.entry(a).or_default().push(b);
            meeting.entry(b).or_default().push(a);
        });
    meeting
        .into_iter()
        .filter(|(corner, others)| {
            let arms = others
                .iter()
                .map(|&other| &points[other] - &points[*corner])
                .collect::<Vec<_>>();
            arms.iter().enumerate().any(|(index, arm)| {
                arms[index + 1..]
                    .iter()
                    .any(|next| arm * next > arm.norm() * next.norm() * SHARP)
            })
        })
        .map(|(corner, _)| corner)
        .collect()
}

/// How far along a piece from a sharp corner is the point at a distance from it that is a power of
/// two, between a third and two thirds of the length of the piece.
///
/// Parts of different segments that leave a corner then come to have the same length, and no
/// point of one is inside the diametral sphere of another.
fn on_shell(corner: &Coordinate<3>, other: &Coordinate<3>) -> f64 {
    let length = (other - corner).norm().value();
    (length / 1.5).log2().floor().exp2() / length
}

/// A part of a segment.
pub(super) struct Piece {
    /// Its two nodes.
    pub(super) ends: [usize; 2],
    /// The nodes of the segment that it is a part of.
    pub(super) segment: [usize; 2],
}

/// The pieces of segments, split one at a time, with count kept of which are encroached.
pub(super) struct Splitter {
    pub(super) pieces: Vec<Piece>,
    /// The nodes where two of the segments meet at less than a right angle.
    sharp: FxHashSet<usize>,
    crowding: Crowding,
    /// A tetrahedron near the last point added.
    hint: usize,
}

impl Splitter {
    /// The pieces as the tetrahedra have them now.
    pub(super) fn new(delaunay: &Delaunay<3>, pieces: Vec<Piece>) -> Self {
        Self {
            sharp: sharp_corners(&pieces, &delaunay.points),
            crowding: Crowding::new(delaunay, &pieces),
            pieces,
            hint: 0,
        }
    }
    /// The pieces that are not edges, or that have a node inside their diametral spheres.
    pub(super) fn bad(&self) -> Vec<usize> {
        self.crowding.bad()
    }
    /// Where the piece with two nodes as its ends is.
    pub(super) fn piece(&self, ends: [usize; 2]) -> Option<usize> {
        self.crowding.piece(ends)
    }
    /// Splits a piece, returning the node added, or none if it is too short or a node is there.
    pub(super) fn split(&mut self, delaunay: &mut Delaunay<3>, index: usize) -> Option<usize> {
        let Piece {
            ends: [a, b],
            segment,
        } = self.pieces[index];
        let local = match (self.sharp.contains(&a), self.sharp.contains(&b)) {
            (true, false) => on_shell(&delaunay.points[a], &delaunay.points[b]),
            (false, true) => 1.0 - on_shell(&delaunay.points[b], &delaunay.points[a]),
            _ => 0.5,
        };
        let [from, to] = [a, b].map(|node| delaunay.fraction(node, segment));
        let fraction = from + (to - from) * local;
        if fraction == from || fraction == to {
            return None;
        }
        let split = Split::Segment {
            ends: segment,
            fraction,
        };
        let (node, made) = self.insert(delaunay, split)?;
        self.pieces[index].ends = [a, node];
        self.pieces.push(Piece {
            ends: [b, node],
            segment,
        });
        self.crowding.split(index, [a, b], node);
        self.count(delaunay, made);
        Some(node)
    }
    /// Adds a placed point, returning its node and where the tetrahedra to be counted for it start.
    pub(super) fn insert(
        &mut self,
        delaunay: &mut Delaunay<3>,
        split: Split,
    ) -> Option<(usize, usize)> {
        let (node, cavity) = delaunay.place(split, self.hint).ok()?;
        self.crowding.leave(delaunay, &cavity.simplices);
        let made = delaunay.created.len();
        self.hint = delaunay.fill(cavity);
        Some((node, made))
    }
    /// Counts in the tetrahedra made by the last insertion.
    pub(super) fn count(&mut self, delaunay: &mut Delaunay<3>, made: usize) {
        self.crowding.enter(delaunay, &delaunay.created[made..]);
        delaunay.created.truncate(made)
    }
}

impl Delaunay<3> {
    /// Adds points on the segments of the surface until each is made up of edges of tetrahedra,
    /// with no point inside the diametral sphere of any of them, or until the limit on points
    /// is reached, where node `i` of the surface is point `i`.[^1]
    ///
    /// A segment is an edge between two [facets](super::Conformity). A part of one that is not an
    /// edge, or that has a point inside its sphere, is split at its midpoint, unless one of its
    /// ends and not the other is a corner where segments meet at less than a right angle, where it
    /// is split at a distance from that corner that is a power of two, so that the parts around
    /// the corner do not go on encroaching each other.[^2] The facets are not recovered.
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
            .encroached_pieces(&pieces)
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
        })
    }
    /// How far along its segment a node of a piece of it is.
    fn fraction(&self, node: usize, segment: [usize; 2]) -> f64 {
        if node == segment[0] {
            0.0
        } else if node == segment[1] {
            1.0
        } else {
            let Some(Split::Segment { fraction, .. }) = self.splits[node] else {
                unreachable!("a node inside a segment splits it")
            };
            fraction
        }
    }
    /// Splits the pieces that are encroached, in rounds, returning the number of points added.
    pub(super) fn split_pieces(&mut self, pieces: &mut Vec<Piece>, points: usize) -> usize {
        let mut added = 0;
        let mut splitter = Splitter::new(self, take(pieces));
        loop {
            let before = added;
            #[cfg(test)]
            assert_eq!(splitter.bad(), Crowding::new(self, &splitter.pieces).bad());
            for index in splitter.bad() {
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
    /// The pieces that are not edges, or that have a point inside their diametral spheres, in
    /// increasing order.
    ///
    /// A point is inside the sphere of an edge only if one of the nodes of the tetrahedra around it
    /// is, so only those are looked at.
    fn encroached_pieces(&self, pieces: &[Piece]) -> Vec<usize> {
        Crowding::new(self, pieces).bad()
    }
}
