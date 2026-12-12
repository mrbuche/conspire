#[cfg(test)]
mod test;

use crate::{
    geometry::Coordinate,
    hash::{FxHashMap, FxHashSet},
    math::Quantity,
    units::Length,
};

/// The center of a ball through the nodes of a surface facet that is on the surface, its radius,
/// and its distance from the center of the circle through the nodes.
pub(super) type Ball = (Coordinate<3>, Quantity<Length>, Quantity<Length>);

/// What is found from the solid for the tetrahedra of a triangulation, and for the pairs of them
/// that share a face, so that it is found once.
///
/// This holds because the points of a tetrahedron do not move, and a tetrahedron is only ever
/// replaced by others, which have other nodes.
#[derive(Default)]
pub(super) struct Found {
    /// The circumcenter of each tetrahedron, by its sorted nodes, and whether it is inside the
    /// solid, for those whose circumcenter is finite.
    pub(super) sides: FxHashMap<[usize; 4], Option<(Coordinate<3>, bool)>>,
    /// The ball of the facet between two tetrahedra, by their sorted nodes in increasing order,
    /// for those with the surface between their circumcenters.
    pub(super) balls: FxHashMap<[[usize; 4]; 2], Option<Ball>>,
}

impl Found {
    /// Forgets what is found of the tetrahedra, and the pairs of them, that have been replaced.
    ///
    /// This only frees what can not be asked for again.
    pub(super) fn forget(&mut self, replaced: &FxHashSet<[usize; 4]>) {
        replaced.iter().for_each(|nodes| {
            self.sides.remove(nodes);
        });
        self.balls
            .retain(|pair, _| !pair.iter().any(|nodes| replaced.contains(nodes)));
    }
}
