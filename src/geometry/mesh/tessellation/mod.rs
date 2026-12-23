#[cfg(test)]
mod test;

pub(super) mod base;
pub(super) mod corefine;
pub(super) mod cut;
pub(super) mod features;
pub(super) mod from;
pub(super) mod interior;
pub(super) mod into;
pub(super) mod manifold;
pub(super) mod read;
pub(super) mod sdf;
pub(super) mod trim;
pub(super) mod watertight;
pub(super) mod write;

use crate::{
    geometry::{Direction, Directions, bvh::BoundingVolumeHierarchy, mesh::Mesh},
    math::{Reference, TensorRank1Vec2D},
    units::Dimensionless,
};
use features::Features;
use interior::Interior;
use std::sync::OnceLock;

const D: usize = 3;

const NORMALIZED_DIRECTIONS: [Direction<D>; 3] = [
    Direction::const_from([0.986187598618801, 0.13847260268289105, 0.09088101362060515]),
    Direction::const_from([0.09587682913992605, 0.9868622869851539, 0.13004022516323552]),
    Direction::const_from([0.12206546310376697, 0.08666652131910639, 0.9887309729141227]),
];

type Normals = TensorRank1Vec2D<D, Reference, Dimensionless>;

/// A surface of triangles, with the normal of each face.
///
/// What is found from the surface alone, such as its bounding volume hierarchy, is found once when
/// first needed and again after the surface is changed.
pub struct Tessellation {
    /// The faces, in blocks, and their nodes.
    mesh: Mesh<D>,
    /// The outward unit normal of each face, in the blocks of the mesh.
    normals: Normals,
    /// The hierarchy that finds the faces near or along a query.
    bvh: OnceLock<BoundingVolumeHierarchy<D>>,
    /// The edges and corners where the surface turns sharply.
    features: OnceLock<Features>,
    /// The faces and normals of every block as one list each.
    flat: OnceLock<Flat>,
    /// Whether points are inside, known for those that no face is near.
    interior: OnceLock<Interior>,
}

/// The faces and their normals as one list each, whatever blocks they are in, indexed as the
/// bounding volume hierarchy indexes them.
struct Flat {
    faces: Vec<[usize; 3]>,
    normals: Directions<D>,
}
