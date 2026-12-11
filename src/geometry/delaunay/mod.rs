#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate, Coordinates,
        predicates::{
            collinear, incircle_perturbed_planar, insphere_perturbed, orient2d_planar, orient3d,
        },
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
    /// Two points, by their indices, are the same.
    Duplicate([usize; 2]),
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
    /// Whether the last of `D + 2` points is inside the ball through the others, with ties broken
    /// by the ranks.
    fn ball<'a>(
        point: impl Fn(usize) -> &'a Coordinate<D>,
        rank: impl Fn(usize) -> usize,
    ) -> Ordering;
    /// The nodes of a simplex of the points that is not flat.
    fn first(points: &Coordinates<D>) -> Result<Vec<usize>, DelaunayError>;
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
    fn ball<'a>(
        point: impl Fn(usize) -> &'a Coordinate<3>,
        rank: impl Fn(usize) -> usize,
    ) -> Ordering {
        let [a, b, c, d, e] = from_fn(point);
        insphere_perturbed(a, b, c, d, e, from_fn(rank))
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
    /// The Delaunay triangulation of the points.
    fn new(points: Coordinates<D>) -> Result<Self, DelaunayError> {
        let order = 0..points.len();
        Self::build(points, order)
    }
    /// Starts from one simplex and inserts the other points in the order given, which changes
    /// nothing about the simplices that result.
    fn build(
        points: Coordinates<D>,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Self, DelaunayError> {
        if points.len() <= D {
            return Err(DelaunayError::Flat);
        }
        let mut first = Self::first(&points)?;
        if Self::orient(|slot| &points[first[slot]]) == Ordering::Less {
            first.swap(1, 2);
        }
        let mut delaunay = Self::from_simplices(points, first.clone());
        let mut hint = 0;
        for node in order {
            if !first.contains(&node) {
                hint = delaunay.insert(node, hint)?;
            }
        }
        Ok(delaunay)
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
                    Self::join(&mut neighbors, &mut unmatched, simplex, index, slot)
                })
            });
        Self {
            points,
            nodes,
            neighbors,
        }
    }
    /// Makes neighbors of two simplices once both have offered the face they share.
    fn join(
        neighbors: &mut [usize],
        unmatched: &mut FxHashMap<[usize; 3], usize>,
        nodes: &[usize],
        index: usize,
        slot: usize,
    ) {
        let here = index * (D + 1) + slot;
        let key = face(nodes, slot);
        if let Some(there) = unmatched.remove(&key) {
            neighbors[here] = there / (D + 1);
            neighbors[there] = index;
        } else {
            unmatched.insert(key, here);
        }
    }
    /// Whether the ball of a simplex holds the point of a node, where the ball of an infinite one
    /// is the half space beyond its hull face.
    fn conflicts(&self, simplex: usize, node: usize, point: &Coordinate<D>) -> bool {
        match self.infinite(simplex) {
            Some(slot) => match self.orientation(simplex, slot, point) {
                Ordering::Equal => self.conflicts(self.neighbors(simplex)[slot], node, point),
                side => side == Ordering::Greater,
            },
            None => {
                let nodes = self.nodes(simplex);
                Self::ball(
                    |slot| nodes.get(slot).map_or(point, |&other| &self.points[other]),
                    |slot| nodes.get(slot).copied().unwrap_or(node),
                ) == Ordering::Greater
            }
        }
    }
    /// Adds a node by replacing the simplices whose balls hold its point with ones that join the
    /// point to the faces around them,[^1][^2] returning one of those.
    ///
    /// [^1]: A. Bowyer, [Comput. J. **24**, 162 (1981)](https://doi.org/10.1093/comjnl/24.2.162).
    /// [^2]: D. F. Watson, [Comput. J. **24**, 167 (1981)](https://doi.org/10.1093/comjnl/24.2.167).
    fn insert(&mut self, node: usize, hint: usize) -> Result<usize, DelaunayError> {
        let point = self.points[node].clone();
        let start = self.locate(&point, hint);
        if let Some(&other) = self.nodes(start).iter().find(|&&other| {
            other != INFINITE && (0..D).all(|axis| self.points[other][axis] == point[axis])
        }) {
            return Err(DelaunayError::Duplicate([other.min(node), other.max(node)]));
        }
        let mut tested = FxHashMap::default();
        tested.insert(start, true);
        let mut cavity = vec![start];
        let mut boundary = Vec::new();
        let mut next = 0;
        while let Some(&simplex) = cavity.get(next) {
            next += 1;
            (0..=D).for_each(|slot| {
                let neighbor = self.neighbors(simplex)[slot];
                let inside = *tested.entry(neighbor).or_insert_with(|| {
                    let inside = self.conflicts(neighbor, node, &point);
                    if inside {
                        cavity.push(neighbor)
                    }
                    inside
                });
                if !inside {
                    let mut nodes = [INFINITE; 4];
                    nodes[..=D].copy_from_slice(self.nodes(simplex));
                    nodes[slot] = node;
                    let back = self
                        .neighbors(neighbor)
                        .iter()
                        .position(|&other| other == simplex)
                        .expect("the neighbor does not point back");
                    boundary.push((nodes, slot, neighbor, back));
                }
            })
        }
        // The new simplices overwrite the old ones first. In three dimensions there can be fewer.
        let end = self.len();
        let indices: Vec<usize> = (0..boundary.len())
            .map(|new| {
                cavity
                    .get(new)
                    .copied()
                    .unwrap_or_else(|| end + new - cavity.len())
            })
            .collect();
        let size = (end + boundary.len().saturating_sub(cavity.len())) * (D + 1);
        self.nodes.resize(size, INFINITE);
        self.neighbors.resize(size, usize::MAX);
        let mut unmatched = FxHashMap::default();
        indices
            .iter()
            .zip(&boundary)
            .for_each(|(&index, &(nodes, slot, outer, back))| {
                let at = index * (D + 1);
                self.nodes[at..=at + D].copy_from_slice(&nodes[..=D]);
                self.neighbors[at + slot] = outer;
                self.neighbors[outer * (D + 1) + back] = index;
                (0..=D).filter(|&other| other != slot).for_each(|other| {
                    Self::join(
                        &mut self.neighbors,
                        &mut unmatched,
                        &nodes[..=D],
                        index,
                        other,
                    )
                })
            });
        let mut created = indices[0];
        let mut unused = cavity.split_off(boundary.len().min(cavity.len()));
        unused.sort_unstable_by(|a, b| b.cmp(a));
        unused.into_iter().for_each(|hole| {
            if self.remove(hole) == created {
                created = hole
            }
        });
        Ok(created)
    }
    /// Removes a simplex that is no longer anyone's neighbor by moving the last one into its
    /// place, returning where that one was.
    fn remove(&mut self, hole: usize) -> usize {
        let last = self.len() - 1;
        if hole != last {
            (0..=D).for_each(|slot| {
                let neighbor = self.neighbors(last)[slot];
                let back = self
                    .neighbors(neighbor)
                    .iter()
                    .position(|&other| other == last)
                    .expect("the neighbor does not point back");
                self.neighbors[neighbor * (D + 1) + back] = hole;
            });
            self.nodes.copy_within(last * (D + 1).., hole * (D + 1));
            self.neighbors.copy_within(last * (D + 1).., hole * (D + 1));
        }
        self.nodes.truncate(last * (D + 1));
        self.neighbors.truncate(last * (D + 1));
        last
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
