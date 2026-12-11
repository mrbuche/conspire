#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate, Coordinates,
        predicates::{collinear, orient3d},
    },
    hash::FxHashMap,
    math::Tensor,
};
use core::{array::from_fn, cmp::Ordering};

/// The node that closes the outside of the convex hull.
const INFINITE: usize = usize::MAX;

/// Why points have no tetrahedralization.
#[derive(Debug, PartialEq)]
pub enum DelaunayError {
    /// All of the points lie in one plane.
    Coplanar,
}

/// Four nodes, and across the face opposite each of them, the neighboring tetrahedron.
///
/// The orientation from [`orient3d`] is [`Ordering::Greater`] for a finite tetrahedron, and an
/// infinite one is so too once a point beyond its hull face replaces [`INFINITE`].
struct Tetrahedron {
    nodes: [usize; 4],
    neighbors: [usize; 4],
}

impl Tetrahedron {
    /// Where [`INFINITE`] is, if the tetrahedron is infinite.
    fn infinite(&self) -> Option<usize> {
        self.nodes.iter().position(|&node| node == INFINITE)
    }
}

/// Tetrahedra covering all of space: finite ones within the convex hull, infinite ones outside.
struct Delaunay {
    points: Coordinates<3>,
    tetrahedra: Vec<Tetrahedron>,
}

impl Delaunay {
    /// The first tetrahedron of the points that do not lie in one plane.
    fn new(points: Coordinates<3>) -> Result<Self, DelaunayError> {
        if points.len() < 4 {
            return Err(DelaunayError::Coplanar);
        }
        let a = &points[0];
        let b = find(&points, |point| (0..3).any(|axis| point[axis] != a[axis]))?;
        let c = find(&points, |point| !collinear(a, &points[b], point))?;
        let d = find(&points, |point| {
            orient3d(a, &points[b], &points[c], point) != Ordering::Equal
        })?;
        let nodes = match orient3d(a, &points[b], &points[c], &points[d]) {
            Ordering::Greater => [0, b, c, d],
            _ => [0, c, b, d],
        };
        Ok(Self::from_tetrahedra(points, vec![nodes]))
    }
    /// The triangulation with these finite tetrahedra, which must be positively oriented and fill
    /// their convex hull.
    fn from_tetrahedra(points: Coordinates<3>, finite: Vec<[usize; 4]>) -> Self {
        let mut open = FxHashMap::default();
        finite.iter().for_each(|&nodes| {
            (0..4).for_each(|slot| {
                let key = face(nodes, slot);
                if open.remove(&key).is_none() {
                    open.insert(key, (nodes, slot));
                }
            })
        });
        let infinite = open.into_values().map(|(mut nodes, slot)| {
            nodes[slot] = INFINITE;
            nodes.swap((slot + 1) % 4, (slot + 2) % 4);
            nodes
        });
        let mut tetrahedra: Vec<Tetrahedron> = finite
            .iter()
            .copied()
            .chain(infinite)
            .map(|nodes| Tetrahedron {
                nodes,
                neighbors: [usize::MAX; 4],
            })
            .collect();
        let mut unmatched = FxHashMap::<[usize; 3], (usize, usize)>::default();
        (0..tetrahedra.len()).for_each(|index| {
            (0..4).for_each(|slot| {
                let key = face(tetrahedra[index].nodes, slot);
                if let Some((other, opposite)) = unmatched.remove(&key) {
                    tetrahedra[index].neighbors[slot] = other;
                    tetrahedra[other].neighbors[opposite] = index;
                } else {
                    unmatched.insert(key, (index, slot));
                }
            })
        });
        Self { points, tetrahedra }
    }
    /// The orientation of the nodes with the point in place of the one in the slot.
    fn orientation(&self, nodes: [usize; 4], slot: usize, point: &Coordinate<3>) -> Ordering {
        let [a, b, c, d] = from_fn(|other| {
            if other == slot {
                point
            } else {
                &self.points[nodes[other]]
            }
        });
        orient3d(a, b, c, d)
    }
    /// Walks from a tetrahedron to the finite one containing the point, or if the point is outside
    /// the convex hull, to an infinite one whose hull face the point is beyond.
    ///
    /// The walk ends because the triangulation is Delaunay.
    fn locate(&self, point: &Coordinate<3>, start: usize) -> usize {
        let mut current = match self.tetrahedra[start].infinite() {
            Some(slot) => self.tetrahedra[start].neighbors[slot],
            None => start,
        };
        loop {
            let tetrahedron = &self.tetrahedra[current];
            if tetrahedron.infinite().is_some() {
                return current;
            }
            match (0..4)
                .find(|&slot| self.orientation(tetrahedron.nodes, slot, point) == Ordering::Less)
            {
                Some(slot) => current = tetrahedron.neighbors[slot],
                None => return current,
            }
        }
    }
}

/// The first node whose point is as wanted, without which the points all lie in one plane.
fn find(
    points: &Coordinates<3>,
    wanted: impl Fn(&Coordinate<3>) -> bool,
) -> Result<usize, DelaunayError> {
    (1..points.len())
        .find(|&node| wanted(&points[node]))
        .ok_or(DelaunayError::Coplanar)
}

/// The sorted nodes of the face opposite a slot.
fn face(nodes: [usize; 4], slot: usize) -> [usize; 3] {
    let mut face = from_fn(|other| nodes[other + usize::from(other >= slot)]);
    face.sort_unstable();
    face
}
