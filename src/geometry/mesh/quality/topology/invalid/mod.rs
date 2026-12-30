#[cfg(test)]
mod test;

use super::{
    adjacency::Tetrahedra,
    change::{POSITIVE, orientation},
};
use crate::geometry::{
    Coordinates,
    mesh::{Mesh, MeshError},
};
use core::cmp::Ordering;

/// How many tetrahedra of a mesh are inverted or flat, which is found exactly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvalidTetrahedra {
    /// The number that are inside out, or none where that cannot be told from being numbered the
    /// other way, which is where two tetrahedra that share a face do not number their nodes so
    /// that it is turned opposite ways from them, or the volume of them all is not positive.
    pub inverted: Option<usize>,
    /// The number with all four nodes on a plane.
    pub flat: usize,
}

impl Mesh<3> {
    /// The numbers of the elements that are flat, or inverted where that can be told, as
    /// [`InvalidTetrahedra`] says, in increasing order.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    pub fn invalid_tetrahedra(&self) -> Result<Vec<usize>, MeshError> {
        let tetrahedra = Tetrahedra::from_mesh(self)?;
        let points = self.coordinates();
        Ok(tetrahedra
            .slots()
            .filter(|&slot| {
                tetrahedra.is_invalid(points, slot)
                    || orientation(points, tetrahedra.nodes(slot)) == Ordering::Equal
            })
            .collect())
    }
}

impl Tetrahedra {
    /// Whether a tetrahedron is inverted or flat, where that can be told.
    pub(super) fn is_invalid(&self, points: &Coordinates<3>, slot: usize) -> bool {
        self.is_repairable() && orientation(points, self.nodes(slot)) != POSITIVE
    }
    /// Whether any of some tetrahedra is inverted or flat, where that can be told.
    pub(super) fn any_invalid(&self, points: &Coordinates<3>, slots: &[usize]) -> bool {
        slots.iter().any(|&slot| self.is_invalid(points, slot))
    }
    /// How many of the tetrahedra are inverted or flat.
    pub(super) fn invalid(&self, points: &Coordinates<3>) -> InvalidTetrahedra {
        let (mut inverted, mut flat) = (0, 0);
        for slot in self.slots() {
            match orientation(points, self.nodes(slot)) {
                Ordering::Equal => flat += 1,
                way if way != POSITIVE => inverted += 1,
                _ => {}
            }
        }
        InvalidTetrahedra {
            inverted: self.is_repairable().then_some(inverted),
            flat,
        }
    }
}
