#[cfg(test)]
mod test;

use crate::{
    geometry::Coordinate,
    math::Quantity,
    units::{Length, ReciprocalLength},
};

/// The center of a ball through the nodes of a surface facet that is on the surface, its radius,
/// its distance from the center of the circle through the nodes, and the curvature of the surface
/// there, which is zero unless it is asked for.
pub(super) type Ball = (
    Coordinate<3>,
    Quantity<Length>,
    Quantity<Length>,
    Quantity<ReciprocalLength>,
);

/// The circumcenter of a tetrahedron and whether it is inside the solid, if the circumcenter is
/// found, with the generation of the slot that it is for.
pub(super) type Side = (u32, Option<(Coordinate<3>, bool)>);

/// The ball of a facet, with the slot of the greater of the two tetrahedra that it is for, and
/// the generations of both.
pub(super) type Kept = (usize, [u32; 2], Option<Ball>);

/// What is found from the solid for the tetrahedra of a triangulation, and for the pairs of them
/// that share a face, so that it is found once.
///
/// It is kept by slot, with the generation of the slot, so that it is only taken to be what is
/// found for the simplex that is there if the slot has not been made into another since.
#[derive(Default)]
pub(super) struct Found {
    /// The side of each slot, with a generation of zero where nothing is found.
    pub(super) sides: Vec<Side>,
    /// The ball of each face, kept at the face of the lesser slot of the two, by four times the
    /// slot and the place of the face.
    pub(super) balls: Vec<Kept>,
    /// Whether to find the curvature of the surface at the center of each ball.
    pub(super) curvature: bool,
}
