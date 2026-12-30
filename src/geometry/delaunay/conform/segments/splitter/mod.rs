use super::{
    super::{super::Split, Delaunay},
    Piece,
    crowding::Crowding,
};
use crate::{
    geometry::{Coordinate, Coordinates},
    hash::{FxHashMap, FxHashSet},
    math::Tensor,
};

/// How far the cosine of the angle between two segments has to be above zero for their corner to
/// be sharp, so that rounding does not make a right angle sharp.
const SHARP: f64 = 1e-12;

/// The nodes where two of the segments meet at less than a right angle.
pub(super) fn sharp_corners(pieces: &[Piece], points: &Coordinates<3>) -> FxHashSet<usize> {
    let mut meeting = FxHashMap::<usize, Vec<usize>>::default();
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
pub(super) fn on_shell(corner: &Coordinate<3>, other: &Coordinate<3>) -> f64 {
    let length = (other - corner).norm().value();
    (length / 1.5).log2().floor().exp2() / length
}

/// The pieces of segments, split one at a time, with count kept of which are encroached.
pub(in super::super) struct Splitter {
    /// The parts that the segments are in now, each an edge to be made.
    pub(in super::super) pieces: Vec<Piece>,
    /// The nodes where two of the segments meet at less than a right angle.
    sharp: FxHashSet<usize>,
    /// Which pieces are encroached, or are not edges.
    crowding: Crowding,
    /// A tetrahedron near the last point added.
    hint: usize,
}

impl Splitter {
    /// The pieces as the tetrahedra have them now.
    pub(in super::super) fn new(delaunay: &Delaunay<3>, pieces: Vec<Piece>) -> Self {
        Self {
            sharp: sharp_corners(&pieces, &delaunay.points),
            crowding: Crowding::new(delaunay, &pieces),
            pieces,
            hint: 0,
        }
    }
    /// The pieces that are not edges, or that have a node inside their diametral spheres.
    pub(in super::super) fn bad(&self) -> Vec<usize> {
        self.crowding.bad()
    }
    /// The pieces that are not edges, in increasing order.
    pub(in super::super) fn missing(&self) -> Vec<usize> {
        self.crowding.missing()
    }
    /// Where the piece with two nodes as its ends is.
    pub(in super::super) fn piece(&self, ends: [usize; 2]) -> Option<usize> {
        self.crowding.piece(ends)
    }
    /// Splits a piece, returning the node added, or none if it is too short or a node is there.
    pub(in super::super) fn split(
        &mut self,
        delaunay: &mut Delaunay<3>,
        index: usize,
    ) -> Option<usize> {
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
    pub(in super::super) fn insert(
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
    pub(in super::super) fn count(&mut self, delaunay: &mut Delaunay<3>, made: usize) {
        self.crowding.enter(delaunay, &delaunay.created[made..]);
        delaunay.created.truncate(made)
    }
}

impl Delaunay<3> {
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
}
