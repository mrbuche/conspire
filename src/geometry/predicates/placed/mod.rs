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

/// A point that is given, or one that is placed in the segment or the triangle of given points.
///
/// A point `a + t (b - a)` of a segment is moved off it by rounding to coordinates. It is a
/// polynomial in the coordinates of the ends and in `t`, so the predicates are decided from those
/// instead,[^1] by the same determinants as for points that are given. So is a point
/// `a + s (b - a) + t (c - a)` of the plane of a triangle, from its corners and `s` and `t`.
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
    /// The point `a + s (b - a) + t (c - a)` of the plane through `a`, `b` and `c`, which is
    /// in the triangle of those where `s` and `t` are not negative and add up to at most one.
    #[cfg_attr(not(test), expect(dead_code))]
    Within {
        /// The corners of the triangle, `a`, `b` and `c`.
        corners: [&'a Coordinate<3>; 3],
        /// How far towards `b` and towards `c` the point is, `s` and `t`.
        weights: [f64; 2],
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
    /// The coordinate along the axis of the given point, or of the first end or corner.
    fn start(&self, axis: usize) -> f64 {
        match self {
            Self::Given(a)
            | Self::Between { ends: [a, _], .. }
            | Self::Within {
                corners: [a, _, _], ..
            } => a[axis].value(),
        }
    }
    /// How far along the axis the point is from the start, if it is not given.
    fn offset<A: Arithmetic>(&self, axis: usize) -> Option<A> {
        match self {
            Self::Given(_) => None,
            Self::Between {
                ends: [a, b],
                fraction,
            } => Some(along(a, b, *fraction, axis)),
            Self::Within {
                corners: [a, b, c],
                weights: [s, t],
            } => Some(along::<A>(a, b, *s, axis).sum(along(a, c, *t, axis))),
        }
    }
    /// The coordinate along the axis, when it can be seen to be a given one.
    fn fixed(&self, axis: usize) -> Option<f64> {
        match self {
            Self::Between { ends: [a, b], .. } if a[axis] != b[axis] => None,
            Self::Within {
                corners: [a, b, c], ..
            } if a[axis] != b[axis] || a[axis] != c[axis] => None,
            _ => Some(self.start(axis)),
        }
    }
}

/// `fraction` times how far `b` is from `a` along the axis.
fn along<A: Arithmetic>(a: &Coordinate<3>, b: &Coordinate<3>, fraction: f64, axis: usize) -> A {
    A::exactly(fraction).times(&A::difference(b[axis].value(), a[axis].value()))
}

/// Whether one coordinate is seen to be the same for all of the points, which zeros the determinants.
fn level<const N: usize>(points: [Placed; N]) -> bool {
    (0..3).any(|axis| {
        points[0]
            .fixed(axis)
            .is_some_and(|value| points.iter().all(|point| point.fixed(axis) == Some(value)))
    })
}

/// `p - q`, with the starts subtracted first so that rounding scales with their distance apart.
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

/// The determinant whose sign is the orientation of four points.
fn orientation<A: Arithmetic>([a, b, c, d]: [Placed; 4]) -> A {
    orient3d::determinant([a, b, c].map(|point| difference(point, d)))
}

/// The determinant whose sign says which side of the sphere through four points the fifth is.
fn sphere<A: Arithmetic>([a, b, c, d, e]: [Placed; 5]) -> A {
    insphere::determinant([a, b, c, d].map(|point| difference(point, e)))
}
