#[cfg(test)]
mod test;

mod adjacency;
mod change;
mod dihedral;
mod flip;
mod improvement;
mod insertion;
mod invalid;
mod removal;
mod size;
mod sliver;

pub use flip::FlipReport;
pub use improvement::{Improvement, ImprovementReport};
pub use insertion::InsertionReport;
pub use invalid::{InvalidTetrahedra, RepairReport};
pub use sliver::SliverReport;

use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh, MeshError},
    },
    math::Quantity,
    units::Angle,
};

impl Mesh<3> {
    /// The smallest dihedral angle of each tetrahedron, in element order.
    ///
    /// A tetrahedron with a face of no area has the angle zero.
    pub fn minimum_dihedral_angles(&self) -> Result<Vec<Quantity<Angle>>, MeshError> {
        self.angles_of_tetrahedra(dihedral::smallest)
    }
    /// The largest dihedral angle of each tetrahedron, in element order.
    ///
    /// A tetrahedron with a face of no area has the angle of a half turn.
    pub fn maximum_dihedral_angles(&self) -> Result<Vec<Quantity<Angle>>, MeshError> {
        self.angles_of_tetrahedra(dihedral::largest)
    }
    /// An angle of each tetrahedron, in element order.
    fn angles_of_tetrahedra(
        &self,
        angle: fn([&Coordinate<3>; 4]) -> Quantity<Angle>,
    ) -> Result<Vec<Quantity<Angle>>, MeshError> {
        let coordinates = self.coordinates();
        let mut angles = Vec::with_capacity(self.number_of_elements());
        for block in self.iter() {
            let Connectivity::Tetrahedral(block) = block else {
                return Err(MeshError::TetrahedraRequired);
            };
            angles.extend(
                block
                    .iter()
                    .map(|nodes| angle(nodes.map(|node| &coordinates[node]))),
            );
        }
        Ok(angles)
    }
}
