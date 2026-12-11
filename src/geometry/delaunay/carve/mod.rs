#[cfg(test)]
mod test;

use super::Delaunay;
use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh},
        solid::SolidOracle,
    },
    math::Quantity,
};

impl Delaunay<3> {
    /// The tetrahedra whose centroids are inside the solid, as a mesh where node `i` is point `i`.
    ///
    /// The faces on the boundary of the mesh are faces of the triangulation, so they follow the
    /// solid only as closely as its points resolve it. Where the points are too far apart, a thin
    /// part of the solid can be lost and a gap bridged.
    pub fn carve(&self, solid: &impl SolidOracle) -> Mesh<3> {
        let elements: Vec<[usize; 4]> = (0..self.number_of_elements())
            .map(|element| self.element(element))
            .filter(|nodes| {
                let centroid = nodes
                    .iter()
                    .map(|&node| &self.points[node])
                    .sum::<Coordinate<3>>()
                    * 0.25;
                solid.signed_distance(&centroid) < Quantity::default()
            })
            .collect();
        (
            vec![Connectivity::Tetrahedral(elements.into())],
            self.points.clone(),
        )
            .into()
    }
}
