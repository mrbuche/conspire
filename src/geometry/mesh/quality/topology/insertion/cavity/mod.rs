#[cfg(test)]
mod test;

use super::{
    super::{adjacency::Tetrahedra, change::MARGIN, dihedral::smallest},
    Insertion, Limits,
};
use crate::{
    geometry::{Coordinate, Coordinates, predicates::orient3d},
    math::{Quantity, Tensor},
    units::Angle,
};
use core::cmp::Ordering;

/// The most tetrahedra that a cavity can grow to.
const MAX_CAVITY: usize = 40;

/// The shortest that an edge to a new node can be, as a part of the shortest edge of its cavity,
/// beside being no shorter than the shortest edge of the mesh.
const SHORTEST_EDGE: f64 = 0.5;

/// A face around a cavity, as the tetrahedron that it would make with the new node, the smallest
/// angle of that, and the tetrahedron on the other side that the cavity can take in, if any.
struct Face {
    /// The smallest dihedral angle of the tetrahedron, or negative infinity if it is turned wrong.
    angle: Quantity<Angle>,
    /// The nodes of the tetrahedron, with the new node in the place of the one that was there.
    corners: [usize; 4],
    /// The tetrahedron on the other side of the face that the cavity can take in, if any.
    across: Option<usize>,
}

impl Tetrahedra {
    /// The best cavity around a point that is grown from a tetrahedron, by taking in the one
    /// across the face that would make the worst tetrahedron with the point.
    pub(super) fn grow(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        slot: usize,
        point: Coordinate<3>,
        way: Ordering,
        limits: Limits,
    ) -> Option<Insertion> {
        let node = points.len();
        let at = |index: usize| {
            if index == node {
                &point
            } else {
                &points[index]
            }
        };
        let face = |corners: [usize; 4], opposite: usize, across: Option<usize>| {
            let mut corners = corners;
            corners[opposite] = node;
            let [a, b, c, d] = corners.map(at);
            let angle = if orient3d(a, b, c, d) == way {
                smallest([a, b, c, d])
            } else {
                Angle::radians(f64::NEG_INFINITY)
            };
            let across = across.filter(|&across| self.way(points, &[slot, across]) == Some(way));
            Face {
                angle,
                corners,
                across,
            }
        };
        let mut cavity = vec![slot];
        let mut faces: Vec<Face> = (0..4)
            .map(|opposite| face(self.nodes(slot), opposite, self.neighbor(slot, opposite)))
            .collect();
        let mut before = angles[slot];
        let mut best: Option<Insertion> = None;
        loop {
            let after = faces
                .iter()
                .map(|face| face.angle)
                .fold(Angle::radians(f64::INFINITY), Quantity::min);
            if after > before + MARGIN
                && best.as_ref().is_none_or(|best| after - before > best.gain)
                && self.keeps_nodes(&cavity, &faces)
                && self.has_no_short_edge(points, &cavity, &point, limits.shortest)
                && {
                    let caps = self.caps(points, &cavity, limits.bounds);
                    faces.iter().all(|face| caps.admits(face.corners.map(at)))
                }
            {
                best = Some(Insertion {
                    old: cavity.clone(),
                    new: faces.iter().map(|face| face.corners).collect(),
                    gain: after - before,
                    point: point.clone(),
                });
            }
            if cavity.len() == MAX_CAVITY {
                break;
            }
            let Some(across) = faces
                .iter()
                .filter_map(|face| Some((face.angle, face.across?)))
                .min_by(|a, b| a.0.value().total_cmp(&b.0.value()))
                .map(|(_, across)| across)
            else {
                break;
            };
            cavity.push(across);
            before = Quantity::min(before, angles[across]);
            faces.retain(|face| face.across != Some(across));
            faces.extend((0..4).filter_map(|opposite| {
                let next = self.neighbor(across, opposite);
                (!next.is_some_and(|next| cavity.contains(&next)))
                    .then(|| face(self.nodes(across), opposite, next))
            }));
        }
        best
    }
    /// Whether every node of a cavity is on one of the faces around it.
    fn keeps_nodes(&self, cavity: &[usize], faces: &[Face]) -> bool {
        cavity.iter().all(|&slot| {
            self.nodes(slot)
                .iter()
                .all(|node| faces.iter().any(|face| face.corners.contains(node)))
        })
    }
    /// Whether no edge from a point to a node of a cavity is shorter than the shortest there was
    /// to begin with, or much shorter than those of the cavity.
    fn has_no_short_edge(
        &self,
        points: &Coordinates<3>,
        cavity: &[usize],
        point: &Coordinate<3>,
        shortest: f64,
    ) -> bool {
        let nearest = cavity
            .iter()
            .flat_map(|&slot| self.nodes(slot))
            .map(|node| (&points[node] - point).norm_squared().value())
            .fold(f64::INFINITY, f64::min);
        let around = self.shortest_edge(points, cavity.iter().copied());
        nearest >= shortest && nearest >= SHORTEST_EDGE * SHORTEST_EDGE * around
    }
}
