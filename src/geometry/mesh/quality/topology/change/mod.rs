#[cfg(test)]
mod test;

use super::{adjacency::Tetrahedra, dihedral::smallest};
use crate::{
    geometry::{Coordinates, predicates::orient3d},
    math::Quantity,
    units::Angle,
};
use core::cmp::Ordering;

/// How much better the smallest dihedral angle must get for a change, so that changes do not cycle.
pub(super) const MARGIN: Quantity<Angle> = Angle::degrees(0.01);

/// The way that [`orientation`] finds a tetrahedron with a positive volume to be turned.
pub(super) const POSITIVE: Ordering = Ordering::Less;

/// The angle that an inverted or flat tetrahedron is ranked by, which is below that of any other.
const INVALID: Quantity<Angle> = Angle::radians(-1.0);

/// A change of tetrahedra into others, and how much better the worst of them is.
pub(super) struct Change {
    /// The tetrahedra that are taken out.
    pub(super) old: Vec<usize>,
    /// The tetrahedra that are put in.
    pub(super) new: Vec<[usize; 4]>,
    /// How much better the smallest dihedral angle of those put in is than of those taken out.
    pub(super) gain: Quantity<Angle>,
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
    /// The smallest dihedral angle of a tetrahedron, which an inverted or flat one is ranked
    /// below all others by.
    pub(super) fn angle(&self, points: &Coordinates<3>, slot: usize) -> Quantity<Angle> {
        if self.is_invalid(points, slot) {
            return INVALID;
        }
        smallest(self.nodes(slot).map(|node| &points[node]))
    }
    /// The smallest dihedral angle of each tetrahedron, in the places of their slots.
    pub(super) fn angles(&self, points: &Coordinates<3>) -> Vec<Quantity<Angle>> {
        let mut angles = Vec::new();
        for slot in self.slots() {
            set(&mut angles, slot, self.angle(points, slot));
        }
        angles
    }
    /// The smallest of the angles of the tetrahedra there are, which are kept in the places of
    /// their slots, with those of slots that are empty not counted.
    pub(super) fn smallest(&self, angles: &[Quantity<Angle>]) -> Quantity<Angle> {
        self.slots()
            .map(|slot| angles[slot])
            .fold(Angle::radians(f64::INFINITY), Quantity::min)
            .max(Angle::radians(0.0))
    }
    /// The way that the tetrahedra that take the place of these are to be turned, if none is
    /// frozen, and they are all in one block, and, unless it is
    /// [known](Tetrahedra::is_repairable), if they are all one way, with volume.
    pub(super) fn way(&self, points: &Coordinates<3>, old: &[usize]) -> Option<Ordering> {
        let block = self.block(old[0]);
        if old
            .iter()
            .any(|&slot| self.is_frozen(slot) || self.block(slot) != block)
        {
            return None;
        }
        if self.is_repairable() {
            return Some(POSITIVE);
        }
        let way = orientation(points, self.nodes(old[0]));
        (way != Ordering::Equal
            && old
                .iter()
                .all(|&slot| orientation(points, self.nodes(slot)) == way))
        .then_some(way)
    }
}

/// Sets the angle of a slot, which is one that is not yet in the list if it is a new one.
pub(super) fn set(angles: &mut Vec<Quantity<Angle>>, slot: usize, angle: Quantity<Angle>) {
    if slot >= angles.len() {
        angles.resize(slot + 1, angle);
    }
    angles[slot] = angle;
}

/// Whether a slot has the smallest angle of those in `among`, the lowest of them if they are
/// equal, so that each set of tetrahedra is tried from one of them and not from each.
pub(super) fn is_worst(
    angles: &[Quantity<Angle>],
    slot: usize,
    among: impl AsRef<[usize]>,
) -> bool {
    among.as_ref().iter().all(|&other| {
        angles[slot]
            .value()
            .total_cmp(&angles[other].value())
            .then(slot.cmp(&other))
            .is_le()
    })
}

/// The way that four nodes are turned, which is found exactly.
pub(super) fn orientation(points: &Coordinates<3>, [a, b, c, d]: [usize; 4]) -> Ordering {
    orient3d(&points[a], &points[b], &points[c], &points[d])
}
