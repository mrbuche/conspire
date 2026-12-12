#[cfg(test)]
mod test;

use super::{Delaunay, Refinement, RefinementReport, refine::key};
use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh},
        solid::SolidOracle,
    },
    hash::FxHashSet,
    math::{Quantity, Tensor},
    units::Length,
};

impl Delaunay<3> {
    /// The tetrahedra whose centroids are inside the solid, as a mesh where node `i` is point `i`.
    ///
    /// The faces on the boundary of the mesh are faces of the triangulation, so they follow the
    /// solid only as closely as its points resolve it. Where the points are too far apart, a thin
    /// part of the solid can be lost and a gap bridged.
    pub fn carve(&self, solid: &impl SolidOracle) -> Mesh<3> {
        self.keep(|delaunay, element| delaunay.centroid_is_inside(element, solid))
    }
    /// [Refines](Self::refine_with_size) the tetrahedra whose centroids are inside the solid, and
    /// returns them as [`carve`](Self::carve) would, as a mesh where node `i` is point `i`, with
    /// what the refinement did.
    ///
    /// Which tetrahedra are inside is decided once, before refining, and the faces between them
    /// and the others do not change, so the mesh has the same boundary and volume as the one
    /// carved before. The tetrahedra that replace them are inside, whatever their centroids,
    /// and carving again afterwards could bring a different boundary.
    pub fn refine_in(
        &mut self,
        solid: &impl SolidOracle,
        settings: &Refinement,
        size: impl Fn(&Coordinate<3>) -> Quantity<Length>,
    ) -> (Mesh<3>, RefinementReport) {
        let before = self.points.len();
        let inside: FxHashSet<[usize; 4]> = (0..self.elements)
            .filter(|&element| self.centroid_is_inside(element, solid))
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
    fn centroid_is_inside(&self, element: usize, solid: &impl SolidOracle) -> bool {
        let centroid = self
            .nodes(element)
            .iter()
            .map(|&node| &self.points[node])
            .sum::<Coordinate<3>>()
            * 0.25;
        solid.signed_distance(&centroid) < Quantity::default()
    }
    fn keep(&self, inside: impl Fn(&Self, usize) -> bool) -> Mesh<3> {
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
