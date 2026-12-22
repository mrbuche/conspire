#[cfg(test)]
mod test;

use super::{Delaunay, DelaunayError, Split};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        predicates::{
            Placed, collinear, incircle_perturbed_planar, insphere_perturbed,
            insphere_perturbed_placed, orient2d_planar, orient3d, orient3d_placed,
        },
    },
    math::{CrossProduct, Quantity, Tensor},
    units::Length,
};
use core::{array::from_fn, cmp::Ordering};

/// What differs between dimensions.
pub trait Predicates<const D: usize> {
    /// The orientation of `D + 1` points.
    fn orient<'a>(point: impl Fn(usize) -> &'a Coordinate<D>) -> Ordering;
    /// Whether the last of `D + 2` points is inside the ball through the others, with ties broken
    /// by the ranks.
    fn ball<'a>(
        point: impl Fn(usize) -> &'a Coordinate<D>,
        rank: impl Fn(usize) -> usize,
    ) -> Ordering;
    /// [`orient`](Self::orient) of points given with their nodes, where one that is placed is
    /// taken to be exactly where it is placed.
    fn orient_nodes<'a>(&'a self, point: impl Fn(usize) -> (usize, &'a Coordinate<D>)) -> Ordering;
    /// [`ball`](Self::ball) of points given with their nodes, which rank them, where one that is
    /// placed is taken to be exactly where it is placed.
    fn ball_nodes<'a>(&'a self, point: impl Fn(usize) -> (usize, &'a Coordinate<D>)) -> Ordering;
    /// The nodes of a simplex of the points that is not flat.
    fn first(points: &Coordinates<D>) -> Result<Vec<usize>, DelaunayError>;
    /// The center and radius of the smallest circle or sphere through the `D` points of a face.
    fn face_sphere(face: [&Coordinate<D>; D]) -> (Coordinate<D>, Quantity<Length>);
}

impl Predicates<2> for Delaunay<2> {
    fn orient<'a>(point: impl Fn(usize) -> &'a Coordinate<2>) -> Ordering {
        let [a, b, c] = from_fn(|slot| planar(point(slot)));
        orient2d_planar(a, b, c)
    }
    fn ball<'a>(
        point: impl Fn(usize) -> &'a Coordinate<2>,
        rank: impl Fn(usize) -> usize,
    ) -> Ordering {
        let [a, b, c, d] = from_fn(|slot| planar(point(slot)));
        incircle_perturbed_planar(a, b, c, d, from_fn(rank))
    }
    fn orient_nodes<'a>(&'a self, point: impl Fn(usize) -> (usize, &'a Coordinate<2>)) -> Ordering {
        Self::orient(|slot| point(slot).1)
    }
    fn ball_nodes<'a>(&'a self, point: impl Fn(usize) -> (usize, &'a Coordinate<2>)) -> Ordering {
        Self::ball(|slot| point(slot).1, |slot| point(slot).0)
    }
    fn first(points: &Coordinates<2>) -> Result<Vec<usize>, DelaunayError> {
        let a = &points[0];
        let b = find(points, |point| point[0] != a[0] || point[1] != a[1])?;
        let c = find(points, |point| {
            orient2d_planar(planar(a), planar(&points[b]), planar(point)) != Ordering::Equal
        })?;
        Ok(vec![0, b, c])
    }
    fn face_sphere([a, b]: [&Coordinate<2>; 2]) -> (Coordinate<2>, Quantity<Length>) {
        ((a + b) * 0.5, (a - b).norm() * 0.5)
    }
}

impl Predicates<3> for Delaunay<3> {
    fn orient<'a>(point: impl Fn(usize) -> &'a Coordinate<3>) -> Ordering {
        let [a, b, c, d] = from_fn(point);
        orient3d(a, b, c, d)
    }
    fn ball<'a>(
        point: impl Fn(usize) -> &'a Coordinate<3>,
        rank: impl Fn(usize) -> usize,
    ) -> Ordering {
        let [a, b, c, d, e] = from_fn(point);
        insphere_perturbed(a, b, c, d, e, from_fn(rank))
    }
    fn orient_nodes<'a>(&'a self, point: impl Fn(usize) -> (usize, &'a Coordinate<3>)) -> Ordering {
        if self.splits.is_empty() {
            Self::orient(|slot| point(slot).1)
        } else {
            let [a, b, c, d] = from_fn(|slot| self.placed(point(slot)));
            orient3d_placed(a, b, c, d)
        }
    }
    fn ball_nodes<'a>(&'a self, point: impl Fn(usize) -> (usize, &'a Coordinate<3>)) -> Ordering {
        if self.splits.is_empty() {
            Self::ball(|slot| point(slot).1, |slot| point(slot).0)
        } else {
            let ranks: [usize; 5] = from_fn(|slot| point(slot).0);
            let [a, b, c, d, e] = from_fn(|slot| self.placed(point(slot)));
            insphere_perturbed_placed(a, b, c, d, e, ranks)
        }
    }
    fn first(points: &Coordinates<3>) -> Result<Vec<usize>, DelaunayError> {
        let a = &points[0];
        let b = find(points, |point| (0..3).any(|axis| point[axis] != a[axis]))?;
        let c = find(points, |point| !collinear(a, &points[b], point))?;
        let d = find(points, |point| {
            orient3d(a, &points[b], &points[c], point) != Ordering::Equal
        })?;
        Ok(vec![0, b, c, d])
    }
    fn face_sphere([a, b, c]: [&Coordinate<3>; 3]) -> (Coordinate<3>, Quantity<Length>) {
        let (b, c) = (b - a, c - a);
        let normal = (&b).cross(&c);
        let offset = (&c * b.norm_squared() - b * c.norm_squared()).cross(normal.normalized())
            / (normal.norm() * 2.0);
        (a + &offset, offset.norm())
    }
}

impl Delaunay<3> {
    /// A point as the predicates take it, which is its coordinates unless its node is placed.
    fn placed<'a>(&'a self, (node, point): (usize, &'a Coordinate<3>)) -> Placed<'a> {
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

fn planar(point: &Coordinate<2>) -> [f64; 2] {
    [point[0].value(), point[1].value()]
}

fn find<const D: usize>(
    points: &Coordinates<D>,
    wanted: impl Fn(&Coordinate<D>) -> bool,
) -> Result<usize, DelaunayError> {
    (1..points.len())
        .find(|&node| wanted(&points[node]))
        .ok_or(DelaunayError::Flat)
}
