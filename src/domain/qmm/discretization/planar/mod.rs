use super::{Discretization, Support};
use crate::{
    domain::{Model, NodalReferenceCoordinates, qmm::block::Block, solid::NodalForcesSolid},
    geometry::mesh::Mesh,
    math::{Current, Quantity, TensorRank1},
    units::{Length, Stress},
};

/// A discretization in the plane extruded by a thickness, for plane strain.
///
/// Its quadrature points and masses are those of the extrusion, and it keeps the thickness
/// because the faces of the mesh, which are extruded edges, have an area that depends on it.
#[derive(Clone, Debug)]
pub struct Planar {
    /// The discretization of the mesh in the plane, with the measures of the extrusion.
    pub(in crate::domain::qmm) discretization: Discretization<2>,
    /// The depth that the mesh is extruded to.
    pub(in crate::domain::qmm) thickness: Quantity<Length>,
}

impl Planar {
    /// The discretization of a mesh of triangles extruded to a thickness.
    pub fn new(
        mesh: &Mesh<2>,
        thickness: Quantity<Length>,
        approximation: Support,
        quadrature: Support,
        seed: u64,
        threads: usize,
    ) -> Result<Self, &'static str> {
        if thickness.is_nan() || thickness <= Quantity::default() {
            return Err("the thickness must be positive");
        }
        let discretization = Discretization::assemble(
            mesh,
            approximation,
            quadrature,
            seed,
            threads,
            |approximation, quadrature| {
                let weights = mesh
                    .integrals(quadrature)?
                    .into_iter()
                    .map(|area| area * thickness)
                    .collect();
                let inner_products = mesh
                    .inner_products(approximation)?
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|(function, area)| (function, area * thickness))
                            .collect()
                    })
                    .collect();
                Ok((weights, inner_products))
            },
        )?;
        Ok(Self {
            discretization,
            thickness,
        })
    }
    pub fn coordinates(&self) -> &NodalReferenceCoordinates<2> {
        self.discretization.coordinates()
    }
    pub fn model<C>(self, constitutive_model: C) -> Model<Block<C, (), 2>, 2> {
        self.discretization.model(constitutive_model)
    }
    /// The nodal forces of a traction on edges of the mesh, through the thickness.
    pub fn traction(
        &self,
        mesh: &Mesh<2>,
        faces: &[Vec<usize>],
        traction: &TensorRank1<2, Current, Stress>,
    ) -> Result<NodalForcesSolid<2>, &'static str> {
        Ok(mesh
            .face_integrals(&self.discretization.basis, faces)?
            .into_iter()
            .map(|length| traction * (length * self.thickness))
            .collect())
    }
}
