#[cfg(test)]
mod test;

use super::{
    adjacency::Tetrahedra,
    change::{POSITIVE, orientation},
    flip::FLIPS_PER_TETRAHEDRON,
    size::Bounds,
};
use crate::{
    geometry::{
        Coordinates,
        mesh::{Connectivity, Mesh, MeshError},
    },
    units::Angle,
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

/// What was done to repair a mesh that was made with inverted or flat tetrahedra.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepairReport {
    /// The inverted and flat tetrahedra there were.
    pub found: InvalidTetrahedra,
    /// Those that could not be taken out.
    pub left: InvalidTetrahedra,
    /// The changes made to the tetrahedra around them.
    pub flips: usize,
    /// The nodes put in, which are after the others.
    pub inserted: usize,
}

impl Mesh<3> {
    /// Takes out the inverted and flat tetrahedra, by flips, and, where nodes are to be put in,
    /// by putting them in where flips do not do it, and leaves all else as it is. It is none,
    /// and nothing is done, where every tetrahedron is positive.
    pub(crate) fn repair_tetrahedra(
        &mut self,
        insert: bool,
    ) -> Result<Option<RepairReport>, MeshError> {
        let points = self.coordinates();
        let positive = self.iter().all(|block| {
            matches!(block, Connectivity::Tetrahedral(block) if block.iter().all(|&nodes| {
                orientation(points, nodes) == POSITIVE
            }))
        });
        if positive {
            return Ok(None);
        }
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let mut points = self.coordinates().clone();
        let bounds = Bounds::size(tetrahedra.largest_circumradius(&points));
        let mut angles = tetrahedra.angles(&points);
        let found = tetrahedra.invalid(&points);
        let (mut flips, mut inserted) = (0, 0);
        let invalid = Angle::radians(0.0);
        loop {
            let flipped =
                tetrahedra.flip(&points, &mut angles, FLIPS_PER_TETRAHEDRON, invalid, bounds);
            let mut changed = flipped.two_to_three + flipped.three_to_two + flipped.edge_removals;
            flips += changed;
            if insert {
                let put = tetrahedra
                    .insert(&mut points, &mut angles, invalid, bounds)
                    .inserted;
                inserted += put;
                changed += put;
            }
            if changed == 0 {
                break;
            }
        }
        let left = tetrahedra.invalid(&points);
        if flips + inserted > 0 {
            if inserted > 0 {
                self.put_in(points, inserted);
            }
            tetrahedra.rebuild(self);
        }
        Ok(Some(RepairReport {
            found,
            left,
            flips,
            inserted,
        }))
    }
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
