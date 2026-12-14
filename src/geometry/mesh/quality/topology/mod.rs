#[cfg(test)]
mod test;

// The operations that edit the adjacency come with the next layers.
#[allow(dead_code)]
mod adjacency;
mod dihedral;

use crate::{
    geometry::mesh::{Connectivity, Mesh, MeshError},
    math::Scalar,
};

impl Mesh<3> {
    /// The smallest dihedral angle of each tetrahedron, in degrees, in element order.
    ///
    /// A tetrahedron with a face of no area has the angle zero.
    pub fn minimum_dihedral_angles(&self) -> Result<Vec<Scalar>, MeshError> {
        Ok(self
            .dihedral_angles()?
            .into_iter()
            .map(|angles| {
                angles.map_or(0.0, |angles| {
                    angles.into_iter().fold(Scalar::INFINITY, Scalar::min)
                })
            })
            .collect())
    }
    /// The largest dihedral angle of each tetrahedron, in degrees, in element order.
    ///
    /// A tetrahedron with a face of no area has the angle 180.
    pub fn maximum_dihedral_angles(&self) -> Result<Vec<Scalar>, MeshError> {
        Ok(self
            .dihedral_angles()?
            .into_iter()
            .map(|angles| {
                angles.map_or(180.0, |angles| {
                    angles.into_iter().fold(Scalar::NEG_INFINITY, Scalar::max)
                })
            })
            .collect())
    }
    fn dihedral_angles(&self) -> Result<Vec<Option<[Scalar; 6]>>, MeshError> {
        let coordinates = self.coordinates();
        let mut angles = Vec::with_capacity(self.number_of_elements());
        for block in self.iter() {
            let Connectivity::Tetrahedral(block) = block else {
                return Err(MeshError::TetrahedraRequired);
            };
            angles.extend(
                block
                    .iter()
                    .map(|nodes| dihedral::dihedral_angles(nodes.map(|node| &coordinates[node]))),
            );
        }
        Ok(angles)
    }
}
