#[cfg(test)]
mod test;

use crate::math::assert::AssertionError;
use core::{
    error::Error,
    fmt::{self, Debug, Display, Formatter},
};

/// Why points have no triangulation, or a triangulation cannot be made to keep a surface.
#[derive(PartialEq)]
pub enum DelaunayError {
    /// A point, by its index, has a coordinate that is not finite.
    NonFinite(usize),
    /// All of the points lie on one line in two dimensions, or in one plane in three.
    Flat,
    /// Two points, by their indices, are the same. For a point that `insert`
    /// refused, the second is the index it would have had.
    Duplicate([usize; 2]),
    /// What was asked to be kept of a surface is not supported yet.
    Unsupported,
    /// A triangle of a facet, by its nodes, could not be made a face of a tetrahedron.
    Unrecovered([usize; 3]),
    /// A segment of a surface, by its nodes, could not be made up of edges of tetrahedra.
    UnrecoveredSegment([usize; 2]),
    /// A setting is not a finite number that is large enough.
    Invalid,
}

impl Display for DelaunayError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(point) => write!(f, "Point {point} is not finite."),
            Self::Flat => write!(f, "The points all lie on one line or in one plane."),
            Self::Duplicate([a, b]) => write!(f, "Points {a} and {b} are the same."),
            Self::Unsupported => write!(f, "That kind of boundary is not supported yet."),
            Self::Unrecovered([a, b, c]) => {
                write!(
                    f,
                    "The triangle of points {a}, {b} and {c} could not be recovered."
                )
            }
            Self::Invalid => write!(f, "A setting is not a finite number that is large enough."),
            Self::UnrecoveredSegment([a, b]) => {
                write!(
                    f,
                    "The segment from point {a} to point {b} could not be recovered."
                )
            }
        }
    }
}

impl Debug for DelaunayError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "\n{self}\n")
    }
}

impl Error for DelaunayError {}

impl From<DelaunayError> for AssertionError {
    fn from(error: DelaunayError) -> Self {
        Self {
            message: error.to_string(),
        }
    }
}
