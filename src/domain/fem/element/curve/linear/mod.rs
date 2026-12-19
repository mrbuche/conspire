mod line;

use crate::fem::element::curve::CurveElement;

pub use line::Line;

pub type LinearCurveElement<const D: usize, const G: usize, const N: usize> =
    CurveElement<D, G, N, 1>;
