#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate, Coordinates,
        predicates::{collinear, orient2d_planar, orient3d},
    },
    hash::FxHashMap,
    math::Tensor,
};
use core::{array::from_fn, cmp::Ordering};

/// The node that closes the outside of the convex hull.
const INFINITE: usize = usize::MAX;

/// Why points have no triangulation.
#[derive(Debug, PartialEq)]
pub enum DelaunayError {
    /// All of the points lie on one line in two dimensions, or in one plane in three.
    Flat,
}

/// Simplices covering all of space: finite ones within the convex hull, infinite ones outside.
///
/// Each has `D + 1` nodes, and across the face opposite each of them, a neighbor. The orientation
/// of a finite simplex is [`Ordering::Greater`], and an infinite one is so too once a point beyond
/// its hull face replaces [`INFINITE`].
struct Delaunay<const D: usize> {
    points: Coordinates<D>,
    nodes: Vec<usize>,
    neighbors: Vec<usize>,
}

/// What differs between dimensions.
trait Predicates<const D: usize> {
    /// The orientation of `D + 1` points.
    fn orient<'a>(point: impl Fn(usize) -> &'a Coordinate<D>) -> Ordering;
    /// The nodes of a simplex of the points that is not flat.
    fn first(points: &Coordinates<D>) -> Result<Vec<usize>, DelaunayError>;
}

impl Predicates<2> for Delaunay<2> {
    fn orient<'a>(point: impl Fn(usize) -> &'a Coordinate<2>) -> Ordering {
        let [a, b, c] = from_fn(|slot| planar(point(slot)));
        orient2d_planar(a, b, c)
    }
    fn first(points: &Coordinates<2>) -> Result<Vec<usize>, DelaunayError> {
        let a = &points[0];
        let b = find(points, |point| point[0] != a[0] || point[1] != a[1])?;
        let c = find(points, |point| {
            orient2d_planar(planar(a), planar(&points[b]), planar(point)) != Ordering::Equal
        })?;
        Ok(vec![0, b, c])
    }
}

impl Predicates<3> for Delaunay<3> {
    fn orient<'a>(point: impl Fn(usize) -> &'a Coordinate<3>) -> Ordering {
        let [a, b, c, d] = from_fn(point);
        orient3d(a, b, c, d)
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
}

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    /// The first simplex of the points that are not flat.
    fn new(points: Coordinates<D>) -> Result<Self, DelaunayError> {
        if points.len() <= D {
            return Err(DelaunayError::Flat);
        }
        let mut nodes = Self::first(&points)?;
        if Self::orient(|slot| &points[nodes[slot]]) == Ordering::Less {
            nodes.swap(1, 2);
        }
        Ok(Self::from_simplices(points, nodes))
    }
    /// The triangulation with these finite simplices, which must be positively oriented and fill
    /// their convex hull.
    fn from_simplices(points: Coordinates<D>, mut nodes: Vec<usize>) -> Self {
        let mut open = FxHashMap::default();
        nodes.chunks_exact(D + 1).for_each(|simplex| {
            (0..=D).for_each(|slot| {
                let key = face(simplex, slot);
                if open.remove(&key).is_none() {
                    open.insert(key, (simplex, slot));
                }
            })
        });
        let infinite: Vec<usize> = open
            .into_values()
            .flat_map(|(simplex, slot)| {
                let mut simplex = simplex.to_vec();
                simplex[slot] = INFINITE;
                simplex.swap((slot + 1) % (D + 1), (slot + 2) % (D + 1));
                simplex
            })
            .collect();
        nodes.extend(infinite);
        let mut neighbors = vec![usize::MAX; nodes.len()];
        let mut unmatched = FxHashMap::<[usize; 3], usize>::default();
        nodes
            .chunks_exact(D + 1)
            .enumerate()
            .for_each(|(index, simplex)| {
                (0..=D).for_each(|slot| {
                    let here = index * (D + 1) + slot;
                    let key = face(simplex, slot);
                    if let Some(there) = unmatched.remove(&key) {
                        neighbors[here] = there / (D + 1);
                        neighbors[there] = index;
                    } else {
                        unmatched.insert(key, here);
                    }
                })
            });
        Self {
            points,
            nodes,
            neighbors,
        }
    }
    fn len(&self) -> usize {
        self.nodes.len() / (D + 1)
    }
    fn nodes(&self, simplex: usize) -> &[usize] {
        &self.nodes[simplex * (D + 1)..][..D + 1]
    }
    fn neighbors(&self, simplex: usize) -> &[usize] {
        &self.neighbors[simplex * (D + 1)..][..D + 1]
    }
    /// Where [`INFINITE`] is, if the simplex is infinite.
    fn infinite(&self, simplex: usize) -> Option<usize> {
        self.nodes(simplex)
            .iter()
            .position(|&node| node == INFINITE)
    }
    /// The orientation of a simplex with the point in place of the node in the slot.
    fn orientation(&self, simplex: usize, slot: usize, point: &Coordinate<D>) -> Ordering {
        let nodes = self.nodes(simplex);
        Self::orient(|other| {
            if other == slot {
                point
            } else {
                &self.points[nodes[other]]
            }
        })
    }
    /// Walks from a simplex to the finite one containing the point, or if the point is outside the
    /// convex hull, to an infinite one whose hull face the point is beyond.
    ///
    /// The walk ends because the triangulation is Delaunay.
    fn locate(&self, point: &Coordinate<D>, start: usize) -> usize {
        let mut current = match self.infinite(start) {
            Some(slot) => self.neighbors(start)[slot],
            None => start,
        };
        loop {
            if self.infinite(current).is_some() {
                return current;
            }
            match (0..=D).find(|&slot| self.orientation(current, slot, point) == Ordering::Less) {
                Some(slot) => current = self.neighbors(current)[slot],
                None => return current,
            }
        }
    }
}

fn planar(point: &Coordinate<2>) -> [f64; 2] {
    [point[0].value(), point[1].value()]
}

/// The first node whose point is as wanted, without which the points are flat.
fn find<const D: usize>(
    points: &Coordinates<D>,
    wanted: impl Fn(&Coordinate<D>) -> bool,
) -> Result<usize, DelaunayError> {
    (1..points.len())
        .find(|&node| wanted(&points[node]))
        .ok_or(DelaunayError::Flat)
}

/// The sorted nodes of the face opposite a slot, padded in two dimensions.
fn face(simplex: &[usize], slot: usize) -> [usize; 3] {
    let mut face = [INFINITE; 3];
    simplex
        .iter()
        .enumerate()
        .filter(|&(other, _)| other != slot)
        .zip(face.iter_mut())
        .for_each(|((_, &node), entry)| *entry = node);
    face.sort_unstable();
    face
}
