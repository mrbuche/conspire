#[cfg(test)]
mod test;

use super::{
    arithmetic::{Arithmetic, Estimate, Unrounded},
    expansion::Expansion,
    insphere::{self, insphere_perturbed},
    orient3d::{self, orient3d},
};
use crate::geometry::Coordinate;
use core::{array::from_fn, cmp::Ordering};

/// A point that is given, or one that is a fraction of the way from one given point to another.
///
/// A point `a + t (b - a)` of a segment is moved off it by rounding to coordinates. It is a
/// polynomial in the coordinates of the ends and in `t`, so the predicates are decided from those
/// instead,[^1] by the same determinants as for points that are given.
///
/// [^1]: L. Diazzi, D. Panozzo, A. Vaxman and M. Attene, [ACM Trans. Graph. **42**, 181 (2023)](https://doi.org/10.1145/3618352).
#[derive(Clone, Copy, Debug)]
pub enum Placed<'a> {
    /// A given point.
    Given(&'a Coordinate<3>),
    /// The point `a + t (b - a)` of the segment from `a` to `b`, with `t` the fraction.
    Between {
        /// The ends of the segment, `a` and `b`.
        ends: [&'a Coordinate<3>; 2],
        /// How far along it the point is, in the interval from zero to one.
        fraction: f64,
    },
}

/// [`orient3d`](super::orient3d) of [`Placed`] points, exactly.
pub fn orient3d_placed(a: Placed, b: Placed, c: Placed, d: Placed) -> Ordering {
    if let [
        Placed::Given(a),
        Placed::Given(b),
        Placed::Given(c),
        Placed::Given(d),
    ] = [a, b, c, d]
    {
        orient3d(a, b, c, d)
    } else if level([a, b, c, d]) {
        Ordering::Equal
    } else {
        orientation::<Estimate>([a, b, c, d])
            .certain_sign()
            .or_else(|| orientation::<Unrounded>([a, b, c, d]).certain_sign())
            .unwrap_or_else(|| orientation::<Expansion>([a, b, c, d]).sign())
    }
}

/// [`insphere_perturbed`](super::insphere_perturbed) of [`Placed`] points, exactly.
pub fn insphere_perturbed_placed(
    a: Placed,
    b: Placed,
    c: Placed,
    d: Placed,
    e: Placed,
    ranks: [usize; 5],
) -> Ordering {
    if let [
        Placed::Given(a),
        Placed::Given(b),
        Placed::Given(c),
        Placed::Given(d),
        Placed::Given(e),
    ] = [a, b, c, d, e]
    {
        insphere_perturbed(a, b, c, d, e, ranks)
    } else if level([a, b, c, d, e]) {
        Ordering::Equal
    } else {
        sphere::<Estimate>([a, b, c, d, e])
            .certain_sign()
            .or_else(|| sphere::<Unrounded>([a, b, c, d, e]).certain_sign())
            .unwrap_or_else(|| sphere::<Expansion>([a, b, c, d, e]).sign())
            .then_with(|| insphere::tie([a, b, c, d, e], ranks, orient3d_placed))
    }
}

impl Placed<'_> {
    /// The coordinate along the axis of the given point, or of the start of the segment.
    fn start(&self, axis: usize) -> f64 {
        match self {
            Self::Given(point) => point[axis].value(),
            Self::Between { ends: [a, _], .. } => a[axis].value(),
        }
    }
    /// How far along the axis the point is from the start of its segment, if it is on one.
    fn offset<A: Arithmetic>(&self, axis: usize) -> Option<A> {
        match self {
            Self::Given(_) => None,
            Self::Between {
                ends: [a, b],
                fraction,
            } => {
                Some(A::exactly(*fraction).times(&A::difference(b[axis].value(), a[axis].value())))
            }
        }
    }
    /// The coordinate along the axis, when it can be seen to be a given one.
    fn fixed(&self, axis: usize) -> Option<f64> {
        match self {
            Self::Between { ends: [a, b], .. } if a[axis] != b[axis] => None,
            _ => Some(self.start(axis)),
        }
    }
}

/// Whether one coordinate can be seen to be the same for all of the points, which are then in a
/// plane, and so also leave every determinant here zero.
fn level<const N: usize>(points: [Placed; N]) -> bool {
    (0..3).any(|axis| {
        points[0]
            .fixed(axis)
            .is_some_and(|value| points.iter().all(|point| point.fixed(axis) == Some(value)))
    })
}

/// `p - q`, with the starts of their segments subtracted first, so that the rounding error scales
/// with how far apart the points are.
fn difference<A: Arithmetic>(p: Placed, q: Placed) -> [A; 3] {
    from_fn(|axis| {
        let mut difference = A::difference(p.start(axis), q.start(axis));
        if let Some(offset) = p.offset(axis) {
            difference = difference.sum(offset);
        }
        if let Some(offset) = q.offset(axis) {
            difference = difference.minus(offset);
        }
        difference.compact()
    })
}

fn orientation<A: Arithmetic>([a, b, c, d]: [Placed; 4]) -> A {
    orient3d::determinant([a, b, c].map(|point| difference(point, d)))
}

fn sphere<A: Arithmetic>([a, b, c, d, e]: [Placed; 5]) -> A {
    insphere::determinant([a, b, c, d].map(|point| difference(point, e)))
}
