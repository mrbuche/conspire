#[cfg(test)]
mod test;

use super::{adjacency::Tetrahedra, dihedral::smallest};
use crate::{
    geometry::{
        Coordinates,
        mesh::{Mesh, MeshError},
        predicates::orient3d,
    },
    math::Quantity,
    units::Angle,
};
use core::cmp::Ordering;

/// How much better the smallest dihedral angle must get for a flip, so that flips do not cycle.
const MARGIN: Quantity<Angle> = Angle::degrees(0.01);

/// How many flips are made for each tetrahedron before the rest are left.
const FLIPS_PER_TETRAHEDRON: usize = 10;

/// What [`Mesh::flip_tetrahedra`] did.
#[derive(Debug, PartialEq)]
pub struct FlipReport {
    /// The number of flips of two tetrahedra into three.
    pub two_to_three: usize,
    /// The number of flips of three tetrahedra into two.
    pub three_to_two: usize,
    /// The smallest dihedral angle of the mesh before.
    pub before: Quantity<Angle>,
    /// The smallest dihedral angle of the mesh after.
    pub after: Quantity<Angle>,
    /// Whether it stopped at the limit on the number of flips, with flips left to make.
    pub limited: bool,
}

impl Mesh<3> {
    /// Flips tetrahedra of the mesh where that raises the smallest dihedral angle among those
    /// flipped, taking the worst tetrahedra first, until there is no such flip, and returns what
    /// was done.
    ///
    /// Two tetrahedra that share a face become three that share an edge, and three that share
    /// an edge become two that share a face. A flip is made only if the new tetrahedra fill the
    /// space of the old ones, so the faces around them, and the nodes, are left as they are. A
    /// tetrahedron is left as it is if a side set names it, and a flip does not cross from one
    /// block of the mesh to another or from one label of its elements to another. Side sets are
    /// given the new numbers of the elements, and the elements of a block are in the order of
    /// the tetrahedra that were put in, which are in the places of those taken out.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    pub fn flip_tetrahedra(&mut self) -> Result<FlipReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let report = tetrahedra.flip(self.coordinates(), FLIPS_PER_TETRAHEDRON);
        if report.two_to_three + report.three_to_two > 0 {
            tetrahedra.rebuild(self);
        }
        Ok(report)
    }
}

/// A change of tetrahedra into others, and how much better the worst of them is.
struct Flip {
    old: Vec<usize>,
    new: Vec<[usize; 4]>,
    gain: Quantity<Angle>,
}

impl Tetrahedra {
    pub(super) fn flip(&mut self, points: &Coordinates<3>, per_tetrahedron: usize) -> FlipReport {
        let before = self.smallest(points);
        let limit = per_tetrahedron * self.len();
        let (mut two_to_three, mut three_to_two, mut limited) = (0, 0, false);
        let mut queue: Vec<usize> = self.slots().collect();
        'passes: while !queue.is_empty() {
            let mut keyed: Vec<(f64, usize)> = queue
                .iter()
                .map(|&slot| (self.angle(points, slot).value(), slot))
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut next = Vec::new();
            for (_, slot) in keyed {
                if !self.is_alive(slot) {
                    continue;
                }
                let Some(flip) = self.best(points, slot) else {
                    continue;
                };
                if two_to_three + three_to_two == limit {
                    limited = true;
                    break 'passes;
                }
                if flip.old.len() == 2 {
                    two_to_three += 1;
                } else {
                    three_to_two += 1;
                }
                let made = self
                    .replace(&flip.old, &flip.new)
                    .expect("the faces of a flip are those that it takes out");
                next.extend(made);
            }
            next.sort_unstable();
            next.dedup();
            queue = next
                .into_iter()
                .filter(|&slot| self.is_alive(slot))
                .collect();
        }
        FlipReport {
            two_to_three,
            three_to_two,
            before,
            after: self.smallest(points),
            limited,
        }
    }
    fn angle(&self, points: &Coordinates<3>, slot: usize) -> Quantity<Angle> {
        smallest(self.nodes(slot).map(|node| &points[node]))
    }
    fn smallest(&self, points: &Coordinates<3>) -> Quantity<Angle> {
        self.slots()
            .map(|slot| self.angle(points, slot))
            .fold(Angle::radians(f64::INFINITY), Quantity::min)
    }
    /// The flip of the tetrahedron and its neighbors that does the most good, if any does.
    fn best(&self, points: &Coordinates<3>, slot: usize) -> Option<Flip> {
        let corners = self.nodes(slot);
        let mut best: Option<Flip> = None;
        let mut consider = |flip: Option<Flip>| {
            if let Some(flip) = flip
                && flip.gain > MARGIN
                && best.as_ref().is_none_or(|best| flip.gain > best.gain)
            {
                best = Some(flip);
            }
        };
        for opposite in 0..4 {
            consider(self.two_to_three(points, slot, opposite));
        }
        for first in 0..4 {
            for second in first + 1..4 {
                consider(self.three_to_two(points, slot, [corners[first], corners[second]]));
            }
        }
        best
    }
    /// The flip of a tetrahedron and its neighbor across the face opposite a node into three
    /// around the edge between the node and the one opposite it on the other side.
    fn two_to_three(&self, points: &Coordinates<3>, slot: usize, opposite: usize) -> Option<Flip> {
        let across = self.neighbor(slot, opposite)?;
        let corners = self.nodes(slot);
        let apex = corners[opposite];
        let face: Vec<usize> = (0..4)
            .filter(|&i| i != opposite)
            .map(|i| corners[i])
            .collect();
        let [a, b, c] = face[..] else { return None };
        let other = self
            .nodes(across)
            .into_iter()
            .find(|node| !face.contains(node))?;
        if !crosses(points, [a, b, c], apex, other) {
            return None;
        }
        self.flip_of(
            points,
            vec![slot, across],
            vec![
                [a, b, apex, other],
                [b, c, apex, other],
                [c, a, apex, other],
            ],
        )
    }
    /// The flip of the three tetrahedra around an edge into two on either side of the triangle
    /// that their other nodes make.
    fn three_to_two(&self, points: &Coordinates<3>, slot: usize, edge: [usize; 2]) -> Option<Flip> {
        let ring = self.ring(slot, edge, 3)?;
        if ring.len() != 3 {
            return None;
        }
        let mut triangle: Vec<usize> = ring
            .iter()
            .flat_map(|&member| self.nodes(member))
            .filter(|node| !edge.contains(node))
            .collect();
        triangle.sort_unstable();
        triangle.dedup();
        let [a, b, c] = triangle[..] else { return None };
        if !crosses(points, [a, b, c], edge[0], edge[1]) {
            return None;
        }
        self.flip_of(points, ring, vec![[a, b, c, edge[0]], [a, b, c, edge[1]]])
    }
    /// The flip that takes out `old` and puts in `new`, with each of the new tetrahedra turned
    /// to the way that the old ones are, if they all are one way and can be flipped.
    fn flip_of(
        &self,
        points: &Coordinates<3>,
        old: Vec<usize>,
        mut new: Vec<[usize; 4]>,
    ) -> Option<Flip> {
        let group = self.group(old[0]);
        if old
            .iter()
            .any(|&slot| self.is_frozen(slot) || self.group(slot) != group)
        {
            return None;
        }
        let way = orientation(points, self.nodes(old[0]));
        if way == Ordering::Equal
            || old
                .iter()
                .any(|&slot| orientation(points, self.nodes(slot)) != way)
        {
            return None;
        }
        for corners in &mut new {
            match orientation(points, *corners) {
                Ordering::Equal => return None,
                found if found != way => corners.swap(0, 1),
                _ => {}
            }
        }
        let worst = |corners: &mut dyn Iterator<Item = [usize; 4]>| {
            corners
                .map(|corners| smallest(corners.map(|node| &points[node])))
                .fold(Angle::radians(f64::INFINITY), Quantity::min)
        };
        let before = worst(&mut old.iter().map(|&slot| self.nodes(slot)));
        let after = worst(&mut new.iter().copied());
        Some(Flip {
            old,
            new,
            gain: after - before,
        })
    }
}

fn orientation(points: &Coordinates<3>, [a, b, c, d]: [usize; 4]) -> Ordering {
    orient3d(&points[a], &points[b], &points[c], &points[d])
}

/// Whether the segment from `from` to `to` crosses the inside of the triangle, with the two
/// on its different sides, which is found exactly.
fn crosses(points: &Coordinates<3>, [a, b, c]: [usize; 3], from: usize, to: usize) -> bool {
    let side = |x, y, z, w| orientation(points, [x, y, z, w]);
    let (above, below) = (side(a, b, c, from), side(a, b, c, to));
    if above == Ordering::Equal || below == Ordering::Equal || above == below {
        return false;
    }
    let turns = [
        side(from, to, a, b),
        side(from, to, b, c),
        side(from, to, c, a),
    ];
    turns[0] != Ordering::Equal && turns[0] == turns[1] && turns[1] == turns[2]
}
