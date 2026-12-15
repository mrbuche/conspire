#[cfg(test)]
mod test;

use super::{
    adjacency::Tetrahedra,
    dihedral::smallest,
    removal::MAX_RING,
    size::{circumradius, is_within},
};
use crate::{
    geometry::{
        Coordinates,
        mesh::{Mesh, MeshError},
        predicates::orient3d,
    },
    math::Quantity,
    units::{Angle, Length},
};
use core::cmp::Ordering;

/// How much better the smallest dihedral angle must get for a flip, so that flips do not cycle.
pub(super) const MARGIN: Quantity<Angle> = Angle::degrees(0.01);

/// The tetrahedra with a smaller smallest dihedral angle than this are those that changes are tried from.
pub(super) const SEEDS_BELOW: Quantity<Angle> = Angle::degrees(30.0);

/// How many flips are made for each tetrahedron before the rest are left.
pub(super) const FLIPS_PER_TETRAHEDRON: usize = 10;

/// What [`Mesh::flip_tetrahedra`] did.
#[derive(Debug, PartialEq)]
pub struct FlipReport {
    /// The number of flips of two tetrahedra into three.
    pub two_to_three: usize,
    /// The number of flips of three tetrahedra into two.
    pub three_to_two: usize,
    /// The number of times an edge with four to seven tetrahedra around it was removed.
    pub edge_removals: usize,
    /// The smallest dihedral angle of the mesh before.
    pub before: Quantity<Angle>,
    /// The smallest dihedral angle of the mesh after.
    pub after: Quantity<Angle>,
    /// Whether it stopped at the limit on the number of flips, with flips left to make.
    pub limited: bool,
}

impl Mesh<3> {
    /// Flips tetrahedra of the mesh where that raises the smallest dihedral angle among those
    /// changed, taking the worst tetrahedra first, until there is no such change, and returns
    /// what was done.
    ///
    /// Two tetrahedra that share a face become three that share an edge. Three to seven that
    /// share an edge are taken out, and put back as the tetrahedra on the triangles of the
    /// nodes around the edge, cut in the way that has the largest smallest dihedral angle, which
    /// for three is two tetrahedra that share a face. A change is made only if the new
    /// tetrahedra fill the space of the old ones, so the faces around them, and the nodes, are
    /// left as they are. Changes are tried from the tetrahedra with a smallest dihedral angle
    /// under thirty degrees. A tetrahedron is left as it is if a side set names it, and a change
    /// does not cross from one block of the mesh to another or from one label of its elements to
    /// another. Side sets are given the new numbers of the elements, and the elements of a block
    /// are in the order of the tetrahedra that were put in, which are in the places of those
    /// taken out.
    ///
    /// No tetrahedron is made with a circumradius larger than the largest that the mesh has, unless
    /// those that it takes the place of have a larger one.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    pub fn flip_tetrahedra(&mut self) -> Result<FlipReport, MeshError> {
        self.flip_below(SEEDS_BELOW)
    }
    /// Flips from the tetrahedra with a smaller smallest dihedral angle than the one given.
    fn flip_below(&mut self, seeds_below: Quantity<Angle>) -> Result<FlipReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let size_limit = tetrahedra.largest_circumradius(self.coordinates());
        let report = tetrahedra.flip(
            self.coordinates(),
            FLIPS_PER_TETRAHEDRON,
            seeds_below,
            size_limit,
        );
        if report.two_to_three + report.three_to_two + report.edge_removals > 0 {
            tetrahedra.rebuild(self);
        }
        Ok(report)
    }
}

/// A change of tetrahedra into others, and how much better the worst of them is.
pub(super) struct Flip {
    pub(super) old: Vec<usize>,
    pub(super) new: Vec<[usize; 4]>,
    pub(super) gain: Quantity<Angle>,
}

impl Tetrahedra {
    pub(super) fn flip(
        &mut self,
        points: &Coordinates<3>,
        per_tetrahedron: usize,
        seeds_below: Quantity<Angle>,
        size_limit: Quantity<Length>,
    ) -> FlipReport {
        let before = self.smallest(points);
        let limit = per_tetrahedron * self.len();
        let (mut two_to_three, mut three_to_two, mut edge_removals) = (0, 0, 0);
        let mut limited = false;
        let mut angles: Vec<Quantity<Angle>> = Vec::new();
        for slot in self.slots().collect::<Vec<_>>() {
            set(&mut angles, slot, self.angle(points, slot));
        }
        let mut queue: Vec<usize> = self
            .slots()
            .filter(|&slot| angles[slot] < seeds_below)
            .collect();
        'passes: while !queue.is_empty() {
            let mut keyed: Vec<(f64, usize)> = queue
                .iter()
                .map(|&slot| (angles[slot].value(), slot))
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut next = Vec::new();
            for (_, slot) in keyed {
                if !self.is_alive(slot) {
                    continue;
                }
                let Some(flip) = self.best(points, &angles, slot, size_limit) else {
                    continue;
                };
                if two_to_three + three_to_two + edge_removals == limit {
                    limited = true;
                    break 'passes;
                }
                match flip.old.len() {
                    2 => two_to_three += 1,
                    3 => three_to_two += 1,
                    _ => edge_removals += 1,
                }
                let made = self
                    .replace(&flip.old, &flip.new)
                    .expect("the faces of a flip are those that it takes out");
                for &slot in &made {
                    set(&mut angles, slot, self.angle(points, slot));
                    next.push(slot);
                    next.extend((0..4).filter_map(|face| self.neighbor(slot, face)));
                    let corners = self.nodes(slot);
                    for first in 0..4 {
                        for second in first + 1..4 {
                            let edge = [corners[first], corners[second]];
                            next.extend(self.ring(slot, edge, MAX_RING).into_iter().flatten());
                        }
                    }
                }
            }
            next.sort_unstable();
            next.dedup();
            queue = next
                .into_iter()
                .filter(|&slot| self.is_alive(slot) && angles[slot] < seeds_below)
                .collect();
        }
        FlipReport {
            two_to_three,
            three_to_two,
            edge_removals,
            before,
            after: self.smallest(points),
            limited,
        }
    }
    fn angle(&self, points: &Coordinates<3>, slot: usize) -> Quantity<Angle> {
        smallest(self.nodes(slot).map(|node| &points[node]))
    }
    pub(super) fn smallest(&self, points: &Coordinates<3>) -> Quantity<Angle> {
        self.slots()
            .map(|slot| self.angle(points, slot))
            .fold(Angle::radians(f64::INFINITY), Quantity::min)
    }
    /// The flip of the tetrahedron and its neighbors that does the most good, if any does.
    fn best(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        slot: usize,
        size_limit: Quantity<Length>,
    ) -> Option<Flip> {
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
            consider(self.two_to_three(points, angles, slot, opposite, size_limit));
        }
        for first in 0..4 {
            for second in first + 1..4 {
                consider(self.remove_edge(
                    points,
                    angles,
                    slot,
                    [corners[first], corners[second]],
                    size_limit,
                ));
            }
        }
        best
    }
    /// The flip of a tetrahedron and its neighbor across the face opposite a node into three
    /// around the edge between the node and the one opposite it on the other side.
    fn two_to_three(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        slot: usize,
        opposite: usize,
        size_limit: Quantity<Length>,
    ) -> Option<Flip> {
        let across = self.neighbor(slot, opposite)?;
        if !is_worst(angles, slot, [slot, across]) {
            return None;
        }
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
            angles,
            size_limit,
            vec![slot, across],
            vec![
                [a, b, apex, other],
                [b, c, apex, other],
                [c, a, apex, other],
            ],
        )
    }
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
    /// The flip that takes out `old` and puts in `new`, with each of the new tetrahedra turned
    /// to the way that the old ones are, if they all are one way and can be flipped.
    fn flip_of(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        size_limit: Quantity<Length>,
        old: Vec<usize>,
        mut new: Vec<[usize; 4]>,
    ) -> Option<Flip> {
        let way = self.way(points, &old)?;
        for corners in &mut new {
            match orientation(points, *corners) {
                Ordering::Equal => return None,
                found if found != way => corners.swap(0, 1),
                _ => {}
            }
        }
        let before = old
            .iter()
            .map(|&slot| angles[slot])
            .fold(Angle::radians(f64::INFINITY), Quantity::min);
        let bar = before + MARGIN;
        let mut after = Angle::radians(f64::INFINITY);
        for corners in &new {
            after = Quantity::min(after, smallest(corners.map(|node| &points[node])));
            if after <= bar {
                return None;
            }
        }
        let cap = self.cap(points, old.iter().copied(), size_limit);
        if new
            .iter()
            .any(|&corners| !is_within(circumradius(corners.map(|node| &points[node])), cap))
        {
            return None;
        }
        Some(Flip {
            old,
            new,
            gain: after - before,
        })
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

pub(super) fn orientation(points: &Coordinates<3>, [a, b, c, d]: [usize; 4]) -> Ordering {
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
