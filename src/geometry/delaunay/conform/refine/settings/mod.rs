#[cfg(test)]
mod test;

use super::Delaunay;
use crate::{
    hash::FxHashSet,
    math::{Quantity, Tensor},
    units::Length,
};

/// The size that tetrahedra are to be refined to.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Sizing {
    /// The size at a node is the mean length of the edges of the surface that meet there, and
    /// the size of a point added is interpolated in the tetrahedron that it is in.
    Surface,
    /// The same size everywhere, which is not limited by the size of the surface: a size below
    /// the lengths of its edges gives many points inside, though many tetrahedra can still be
    /// left too large where their centers are refused, and one above them gives few, with
    /// tetrahedra that are as large as the surface allows.
    Uniform(Quantity<Length>),
}

/// What [`Delaunay::refined_mesh`] is to do inside a surface, with settings that are good for a
/// mesh that is to be improved by [`improve_tetrahedra`](crate::geometry::mesh::Mesh::improve_tetrahedra)
/// after.
///
/// A point is added at the center of the sphere through the nodes of a tetrahedron if its radius
/// is over a [ratio](Interior::ratio) of the [size](Interior::size) there, worst first and in
/// rounds, as is done in Delaunay refinement.[^1][^2] It is not added if it is outside the space
/// that the tetrahedron is in, which a face of the surface can be between, or if a node of what
/// it replaces is nearer than the [spacing](Interior::spacing) allows. The surface is never
/// changed.
///
/// The defaults, a ratio of 1.2 and a spacing of 0.7, are not those of the papers, which bound
/// the ratio of the radius to the shortest edge of every tetrahedron, but are values that did well
/// in tests. Inside smooth surfaces they left under one tetrahedron in fifty too large, and often
/// none, each because its center is outside the surface.
///
/// [^1]: J. R. Ruppert, [J. Algorithms **18**, 548 (1995)](https://doi.org/10.1006/jagm.1995.1021).
/// [^2]: J. R. Shewchuk, [Proc. 14th Ann. Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interior {
    pub(super) ratio: f64,
    pub(super) spacing: f64,
    pub(super) points: usize,
    pub(super) rounds: usize,
    pub(super) size: Sizing,
}

impl Default for Interior {
    fn default() -> Self {
        Self {
            ratio: 1.2,
            spacing: 0.7,
            points: 1_000_000,
            rounds: 40,
            size: Sizing::Surface,
        }
    }
}

impl Interior {
    /// The default settings: a ratio of 1.2, a spacing of 0.7, at most one million points in 40
    /// rounds, and the size of the surface.
    pub fn new() -> Self {
        Self::default()
    }
    /// A point is added in a tetrahedron whose sphere has a radius over this many times the size.
    pub fn ratio(mut self, ratio: f64) -> Self {
        self.ratio = ratio;
        self
    }
    /// A point is not added if a node of what it replaces is nearer than this many times the
    /// size.
    pub fn spacing(mut self, spacing: f64) -> Self {
        self.spacing = spacing;
        self
    }
    /// The most points to add.
    pub fn points(mut self, points: usize) -> Self {
        self.points = points;
        self
    }
    /// The most rounds, in each of which every tetrahedron that is too large is considered once.
    pub fn rounds(mut self, rounds: usize) -> Self {
        self.rounds = rounds;
        self
    }
    /// The size that tetrahedra are to be refined to.
    pub fn size(mut self, size: Sizing) -> Self {
        self.size = size;
        self
    }
    /// The size at each node of a triangulation, whose surface is made up of walls.
    pub(in super::super) fn sizes(
        &self,
        delaunay: &Delaunay<3>,
        walls: &FxHashSet<[usize; 3]>,
    ) -> Vec<Quantity<Length>> {
        match self.size {
            Sizing::Surface => delaunay.nodal_sizes(walls),
            Sizing::Uniform(size) => vec![size; delaunay.points().len()],
        }
    }
    /// Whether the ratio, spacing and a uniform size are positive and finite.
    pub(in super::super) fn is_valid(&self) -> bool {
        let positive = |number: f64| number.is_finite() && number > 0.0;
        positive(self.ratio)
            && positive(self.spacing)
            && match self.size {
                Sizing::Surface => true,
                Sizing::Uniform(size) => positive(size.value()),
            }
    }
}

/// What [`Delaunay::refined_mesh`] did inside the surface.
#[derive(Debug, Default, PartialEq)]
pub struct InteriorReport {
    /// The points added.
    pub added: usize,
    /// The rounds that were made.
    pub rounds: usize,
    /// The tetrahedra refused because a wall is between them and their center, or because the
    /// center is not seen from inside by every face of what it would replace, or because a node
    /// would be left with no tetrahedron.
    pub outside: usize,
    /// The tetrahedra with a center that was too near to a node.
    pub too_near: usize,
    /// The times that a tetrahedron that was refused before was passed over, which it is while it
    /// has the same nodes, though what is around it may have changed.
    pub passed_over: usize,
    /// The tetrahedra that are too large still. There are none unless a limit on points or
    /// rounds was reached, or their centers were refused, as [`outside`](Self::outside) and
    /// [`too_near`](Self::too_near) count. Refusals are many where the surface has long thin
    /// triangles, and also where the size is much smaller than the lengths of its edges.
    pub left: usize,
    /// Whether the limit on points or on rounds was reached with tetrahedra left to refine, and
    /// not whether refusals stopped it.
    pub limited: bool,
}
