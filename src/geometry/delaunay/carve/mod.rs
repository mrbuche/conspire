#[cfg(test)]
pub(super) mod test;

use super::{Delaunay, Refinement, RefinementReport, quality::circumcenter_of, refine::key};
use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh},
        oracle::SolidOracle,
    },
    hash::FxHashSet,
    math::{Quantity, Tensor},
    units::Length,
};

impl Delaunay<3> {
    /// The tetrahedra whose circumcenters are inside the solid, as a mesh where node `i` is
    /// point `i`.
    ///
    /// A face is on the boundary of the mesh where the circumcenters of its two tetrahedra are on
    /// opposite sides of the surface, which is the restricted Delaunay triangulation of the
    /// surface. It follows the solid only as closely as its points resolve it: where they are too
    /// far apart for their spacing to be small against the size of the features of the solid, a
    /// thin part can be lost, a gap bridged, and faces left that are not near the surface. A
    /// tetrahedron so flat that its circumcenter is not found to be the same distance from its nodes,
    /// to within rounding, is outside.
    ///
    /// The points that no tetrahedron kept has, such as the corners of the box around a solid
    /// that is seeded, are nodes that no element has, which are there for node `i` to be point
    /// `i`, and which [`remove_unused_nodes`](Mesh::remove_unused_nodes) takes out.
    pub fn carve(&self, solid: &impl SolidOracle) -> Mesh<3> {
        self.keep(|delaunay, element| delaunay.circumcenter_is_inside(element, solid))
    }
    /// [Refines](Self::refine_with_size) the tetrahedra whose circumcenters are inside the solid, and
    /// returns them as [`carve`](Self::carve) would, as a mesh where node `i` is point `i`, with
    /// what the refinement did.
    ///
    /// Which tetrahedra are inside is decided once, before refining, and the faces between them
    /// and the others do not change, so the mesh has the same boundary and volume as the one
    /// carved before. The tetrahedra that replace them are inside, whatever their circumcenters,
    /// and carving again afterwards could bring a different boundary.
    pub fn refine_in(
        &mut self,
        solid: &impl SolidOracle,
        settings: &Refinement,
        size: impl Fn(&Coordinate<3>) -> Quantity<Length>,
    ) -> (Mesh<3>, RefinementReport) {
        let before = self.points.len();
        let inside: FxHashSet<[usize; 4]> = (0..self.elements)
            .filter(|&element| self.circumcenter_is_inside(element, solid))
            .map(|element| key(self.nodes(element)))
            .collect();
        let inside = |delaunay: &Self, simplex: usize| {
            delaunay.infinite(simplex).is_none()
                && (delaunay.nodes(simplex).iter().any(|&node| node >= before)
                    || inside.contains(&key(delaunay.nodes(simplex))))
        };
        let report = self.refine_where(settings, size, inside);
        (self.keep(inside), report)
    }
    fn circumcenter_is_inside(&self, element: usize, solid: &impl SolidOracle) -> bool {
        circumcenter_of(&self.corners(element)).is_some_and(|center| solid.inside(&center))
    }
    pub(super) fn keep(&self, inside: impl Fn(&Self, usize) -> bool) -> Mesh<3> {
        let elements: Vec<[usize; 4]> = (0..self.elements)
            .filter(|&element| inside(self, element))
            .map(|element| self.element(element))
            .collect();
        (
            vec![Connectivity::Tetrahedral(elements.into())],
            self.points.clone(),
        )
            .into()
    }
}
