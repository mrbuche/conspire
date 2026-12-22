#[cfg(test)]
mod test;

mod build;
mod carve;
mod conform;
mod error;
mod found;
mod insert;
mod interface;
mod kernel;
mod locate;
mod order;
mod pending;
mod quality;
mod refine;
mod seed;
mod surface;
mod volume;

pub use conform::{Boundary, ConformReport, Conformity, Interior, InteriorReport, Sizing};
pub use error::DelaunayError;
pub(crate) use quality::{circumsphere, shortest_edge};
pub use refine::{Refinement, RefinementReport};
pub use surface::{SurfaceCriteria, SurfaceFacet, SurfaceReport};
pub use volume::{VolumeCriteria, VolumeReport};

use self::kernel::Predicates;
use crate::{
    geometry::{Coordinate, Coordinates},
    hash::FxHashMap,
};
use core::cmp::Ordering;

/// The node that closes the outside of the convex hull.
const INFINITE: usize = usize::MAX;

/// The first node of a slot that holds no simplex.
const DEAD: usize = usize::MAX - 1;

/// The Delaunay triangulation of points in two or three dimensions: triangles or tetrahedra that
/// fill the convex hull of the points, with every point a node and none inside the circle or sphere
/// through the nodes of any of them.
///
/// Where points are cocircular or cospherical, their indices decide, so that the points alone
/// determine the result, but for the points that [`conform`](Delaunay::conform) adds on segments,
/// which are decided at their exact places and not at their rounded coordinates. Every decision is exact, short of overflow and underflow. Elements can be
/// very flat, so that their volume computed in floating point is not positive.
///
/// It is built from the points with [`TryFrom`], and turns into a
/// [`Mesh`](crate::geometry::mesh::Mesh), in which node `i` is point `i`.
pub struct Delaunay<const D: usize> {
    /// The points, which are the nodes.
    points: Coordinates<D>,
    /// The `D + 1` nodes of each simplex, oriented `Greater`, with `INFINITE` outside the hull.
    nodes: Vec<usize>,
    /// The `D + 1` neighbors of each simplex, each across the face opposite the node in its place.
    neighbors: Vec<usize>,
    /// The number of finite simplices, which come before the infinite ones, when the slots are
    /// compact.
    elements: usize,
    /// The slots that hold no simplex, to be used for the next that are made.
    free: Vec<usize>,
    /// How many times each slot has been made into a simplex, so that what is kept for a simplex
    /// is known to be that of the one that is there.
    generation: Vec<u32>,
    /// The slots made into simplices since this was last taken.
    created: Vec<usize>,
    /// For each node up to the last that splits a segment or a facet, where it is placed, if it
    /// is, which the predicates use in place of its coordinates, as those are rounded from it.
    splits: Vec<Option<Split>>,
}

/// Where a point is that is placed among nodes, rather than given by its coordinates.
#[derive(Clone, Copy)]
enum Split {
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

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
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
    fn len(&self) -> usize {
        self.nodes.len() / (D + 1)
    }
    /// Whether a slot holds a simplex.
    fn alive(&self, simplex: usize) -> bool {
        self.nodes[simplex * (D + 1)] != DEAD
    }
    /// Whether each slot is still the simplex of its generation.
    fn current(&self, slots: &[(usize, u32)]) -> bool {
        slots
            .iter()
            .all(|&(slot, generation)| self.generation[slot] == generation)
    }
    /// Whether a slot holds a finite simplex.
    fn is_finite(&self, simplex: usize) -> bool {
        self.alive(simplex) && self.infinite(simplex).is_none()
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
    /// The orientation of a simplex with a node, or a point that is [`INFINITE`] for not being
    /// one, in place of the node in the slot.
    fn orientation(
        &self,
        simplex: usize,
        slot: usize,
        node: usize,
        point: &Coordinate<D>,
    ) -> Ordering {
        let nodes = self.nodes(simplex);
        self.orient_nodes(|other| {
            if other == slot {
                (node, point)
            } else {
                (nodes[other], &self.points[nodes[other]])
            }
        })
    }
}

fn finite<const D: usize>(point: &Coordinate<D>) -> bool {
    (0..D).all(|axis| point[axis].value().is_finite())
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
