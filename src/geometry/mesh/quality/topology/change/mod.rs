#[cfg(test)]
mod test;

use super::adjacency::Tetrahedra;
use crate::{
    geometry::{Coordinates, predicates::orient3d},
    math::Quantity,
    units::Angle,
};
use core::cmp::Ordering;

/// How much better the smallest dihedral angle must get for a change, so that changes do not cycle.
pub(super) const MARGIN: Quantity<Angle> = Angle::degrees(0.01);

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
    /// The way that the tetrahedra are turned, if they are all one way, with volume, and none is
    /// frozen, and they are all of one group.
    pub(super) fn way(&self, points: &Coordinates<3>, old: &[usize]) -> Option<Ordering> {
        let group = self.group(old[0]);
        if old
            .iter()
            .any(|&slot| self.is_frozen(slot) || self.group(slot) != group)
        {
            return None;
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
