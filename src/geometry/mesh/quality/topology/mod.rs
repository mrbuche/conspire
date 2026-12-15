#[cfg(test)]
mod test;

mod adjacency;
mod change;
mod dihedral;
mod flip;
mod improvement;
mod insertion;
mod removal;
mod size;
mod sliver;

pub use flip::FlipReport;
pub use improvement::{Improvement, ImprovementReport};
pub use insertion::InsertionReport;
pub use sliver::SliverReport;

use crate::{
    geometry::mesh::{Connectivity, Mesh, MeshError},
    math::Quantity,
    units::Angle,
};

impl Mesh<3> {
    /// The smallest dihedral angle of each tetrahedron, in element order.
    ///
    /// A tetrahedron with a face of no area has the angle zero.
    pub fn minimum_dihedral_angles(&self) -> Result<Vec<Quantity<Angle>>, MeshError> {
        Ok(self
            .dihedral_angles()?
            .into_iter()
            .map(|angles| {
                angles.map_or(Angle::radians(0.0), |angles| {
                    angles
                        .into_iter()
                        .fold(Angle::radians(f64::INFINITY), Quantity::min)
                })
            })
            .collect())
    }
    /// The largest dihedral angle of each tetrahedron, in element order.
    ///
    /// A tetrahedron with a face of no area has the angle of a half turn.
    pub fn maximum_dihedral_angles(&self) -> Result<Vec<Quantity<Angle>>, MeshError> {
        Ok(self
            .dihedral_angles()?
            .into_iter()
            .map(|angles| {
                angles.map_or(Angle::degrees(180.0), |angles| {
                    angles
                        .into_iter()
                        .fold(Angle::radians(f64::NEG_INFINITY), Quantity::max)
                })
            })
            .collect())
    }
    fn dihedral_angles(&self) -> Result<Vec<Option<[Quantity<Angle>; 6]>>, MeshError> {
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
