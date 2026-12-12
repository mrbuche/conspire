#[cfg(test)]
mod test;

use core::{
    error::Error,
    fmt::{self, Debug, Display, Formatter},
};

/// Why points have no triangulation.
#[derive(PartialEq)]
pub enum DelaunayError {
    /// A point, by its index, has a coordinate that is not finite.
    NonFinite(usize),
    /// All of the points lie on one line in two dimensions, or in one plane in three.
    Flat,
    /// Two points, by their indices, are the same. For a point that `insert`
    /// refused, the second is the index it would have had.
    Duplicate([usize; 2]),
}

impl Display for DelaunayError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(point) => write!(f, "Point {point} is not finite."),
            Self::Flat => write!(f, "The points all lie on one line or in one plane."),
            Self::Duplicate([a, b]) => write!(f, "Points {a} and {b} are the same."),
        }
    }
}

impl Debug for DelaunayError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "\n{self}\n")
    }
}

impl Error for DelaunayError {}
