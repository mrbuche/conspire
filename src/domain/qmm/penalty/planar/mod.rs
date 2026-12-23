#[cfg(test)]
mod test;

use super::Penalty;
use crate::{
    domain::qmm::{Planar, integration::edge_faces},
    geometry::mesh::Mesh,
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::{Length, StressPerLength},
};

impl Planar {
    /// A penalty that holds a displacement component on edges of the mesh near the values of a
    /// function of the position, through the thickness.
    pub fn penalty(
        &self,
        mesh: &Mesh<2>,
        faces: &[Vec<usize>],
        axis: usize,
        value: impl Fn(&ReferenceCoordinate<2>) -> Quantity<Length>,
        stiffness: Quantity<StressPerLength>,
    ) -> Result<Penalty<2>, &'static str> {
        let areas = edge_faces(mesh, faces)?
            .into_iter()
            .map(|(nodes, length)| (nodes, length * self.thickness))
            .collect();
        let products = mesh
            .face_inner_products(&self.discretization.basis, faces)?
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(function, length)| (function, length * self.thickness))
                    .collect()
            })
            .collect();
        self.discretization.measured_penalty(
            areas,
            products,
            mesh.number_of_nodes(),
            axis,
            |node| value(&mesh.coordinates()[node]),
            stiffness,
        )
    }
}
