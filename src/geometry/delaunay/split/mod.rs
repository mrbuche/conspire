use super::{Delaunay, DelaunayError, insert::Cavity};
use crate::{
    geometry::{Coordinate, Coordinates, predicates::Placed},
    math::{Tensor, TensorVec},
};

/// Where a point is that is placed among nodes, rather than given by its coordinates.
#[derive(Clone, Copy)]
pub(super) enum Split {
    /// On the segment between two nodes.
    Segment {
        ends: [usize; 2],
        /// How far from the first end to the second.
        fraction: f64,
    },
    /// In the triangle of three nodes of the surface.
    #[cfg_attr(not(test), expect(dead_code))]
    Facet {
        corners: [usize; 3],
        /// How far from the first corner toward the second and toward the third.
        weights: [f64; 2],
    },
}

impl Split {
    /// The nodes that the point is placed among.
    pub(super) fn nodes(&self) -> &[usize] {
        match self {
            Self::Segment { ends, .. } => ends,
            Self::Facet { corners, .. } => corners,
        }
    }
    /// The coordinates that the point rounds to.
    fn position(&self, points: &Coordinates<3>) -> Coordinate<3> {
        match *self {
            Self::Segment { ends, fraction } => {
                let [a, b] = ends.map(|end| &points[end]);
                a + &(b - a) * fraction
            }
            Self::Facet {
                corners,
                weights: [s, t],
            } => {
                let [a, b, c] = corners.map(|corner| &points[corner]);
                &(a + &(b - a) * s) + &((c - a) * t)
            }
        }
    }
}

impl Delaunay<3> {
    /// Adds the point of a split and finds what inserting it would replace, or neither if a node
    /// is there already.
    pub(super) fn place(
        &mut self,
        split: Split,
        hint: usize,
    ) -> Result<(usize, Cavity), DelaunayError> {
        if let Split::Facet {
            weights: [s, t], ..
        } = split
        {
            debug_assert!(
                s >= 0.0 && t >= 0.0 && s + t <= 1.0,
                "a point of a facet is in its triangle"
            )
        }
        let node = self.points.len();
        let point = split.position(&self.points);
        self.points.push(point);
        self.splits.resize(node, None);
        self.splits.push(Some(split));
        match self.cavity(node, hint) {
            Ok(cavity) => Ok((node, cavity)),
            Err(error) => {
                self.points.swap_remove(node);
                self.splits.pop();
                Err(error)
            }
        }
    }
    /// A point as the predicates take it, which is its coordinates unless its node is placed.
    pub(super) fn placed<'a>(&'a self, (node, point): (usize, &'a Coordinate<3>)) -> Placed<'a> {
        match self.splits.get(node).copied().flatten() {
            Some(Split::Segment { ends, fraction }) => Placed::Between {
                ends: ends.map(|end| &self.points[end]),
                fraction,
            },
            Some(Split::Facet { corners, weights }) => Placed::Within {
                corners: corners.map(|corner| &self.points[corner]),
                weights,
            },
            None => Placed::Given(point),
        }
    }
}
