#[cfg(test)]
mod test;

use super::invalid::InvalidTetrahedra;
use super::{
    adjacency::Tetrahedra,
    change::{Change, MARGIN, is_worst, orientation, set},
    dihedral::smallest,
    removal::MAX_RING,
    size::Bounds,
};
use crate::{
    geometry::{
        Coordinates,
        mesh::{Mesh, MeshError},
    },
    math::Quantity,
    units::Angle,
};
use core::cmp::Ordering;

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
    /// The inverted and flat tetrahedra there were before.
    pub invalid_before: InvalidTetrahedra,
    /// Those that could not be taken out.
    pub invalid_after: InvalidTetrahedra,
    /// Whether it stopped at the limit on the number of flips, with flips left to make.
    pub limited: bool,
}

impl Mesh<3> {
    /// Flips tetrahedra of the mesh where that raises the smallest dihedral angle among those
    /// changed, taking the worst tetrahedra first, until there is no such change, and returns
    /// what was done.
    ///
    /// Two tetrahedra that share a face become three that share an edge.[^1] Three to seven that
    /// share an edge are taken out, and put back as the tetrahedra on the triangles of the
    /// nodes around the edge, cut in the way that has the largest smallest dihedral angle, which
    /// for three is two tetrahedra that share a face.[^2] A change is made only if the new
    /// tetrahedra fill the space of the old ones, so the faces around them, and the nodes, are
    /// left as they are. Changes are tried from the tetrahedra with a smallest dihedral angle
    /// under thirty degrees. A tetrahedron is left as it is if a side set names it, and a change
    /// does not cross from one block of the mesh to another. Side sets are given the new numbers
    /// of the elements, and the elements of a block are in the order of the tetrahedra that were
    /// put in, which are in the places of those taken out. If a block has labels for its
    /// elements, which are their numbers, those put in have the labels of those taken out, in
    /// order, and any more have new ones, above the largest, so that no two are the same.
    ///
    /// No tetrahedron is made with a circumradius larger than the largest that the mesh has, unless
    /// those that it takes the place of have a larger one.
    ///
    /// Where every two tetrahedra that share a face number their nodes so that it is turned
    /// opposite ways from them, and the volume of them all in that numbering is positive, one
    /// that is not positive is inverted or flat. It is taken out before any other, by a change
    /// whose tetrahedra are all positive, which may be larger than those below, and it counts as
    /// having an angle of zero. In any other mesh a change does not take in a tetrahedron that
    /// is flat or turned the other way from those with it. Not every one can be taken out.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    ///
    /// [^1]: B. Joe, [SIAM J. Sci. Comput. **16**, 1292 (1995)](https://doi.org/10.1137/0916075).
    /// [^2]: L. A. Freitag and C. Ollivier-Gooch, [Int. J. Numer. Methods Eng. **40**, 3979 (1997)](https://doi.org/10.1002/(SICI)1097-0207(19971115)40:21%3C3979::AID-NME251%3E3.0.CO;2-9).
    pub fn flip_tetrahedra(&mut self) -> Result<FlipReport, MeshError> {
        self.flip_below(SEEDS_BELOW)
    }
    /// Flips from the tetrahedra with a smaller smallest dihedral angle than the one given.
    fn flip_below(&mut self, seeds_below: Quantity<Angle>) -> Result<FlipReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let bounds = Bounds::size(tetrahedra.largest_circumradius(self.coordinates()));
        let mut angles = tetrahedra.angles(self.coordinates());
        let report = tetrahedra.flip(
            self.coordinates(),
            &mut angles,
            FLIPS_PER_TETRAHEDRON,
            seeds_below,
            bounds,
        );
        if report.two_to_three + report.three_to_two + report.edge_removals > 0 {
            tetrahedra.rebuild(self);
        }
        Ok(report)
    }
}

impl Tetrahedra {
    pub(super) fn flip(
        &mut self,
        points: &Coordinates<3>,
        angles: &mut Vec<Quantity<Angle>>,
        per_tetrahedron: usize,
        seeds_below: Quantity<Angle>,
        bounds: Bounds,
    ) -> FlipReport {
        let before = self.smallest(angles);
        let invalid_before = self.invalid(points);
        let limit = per_tetrahedron * self.len();
        let (mut two_to_three, mut three_to_two, mut edge_removals) = (0, 0, 0);
        let mut limited = false;
        let mut queue: Vec<usize> = self
            .slots()
            .filter(|&slot| angles[slot] < seeds_below)
            .collect();
        let mut edges = Vec::new();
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
                let Some(flip) = self.best(points, angles, slot, bounds) else {
                    continue;
                };
                if two_to_three + three_to_two + edge_removals == limit {
                    limited = true;
                    break 'passes;
                }
                let Ok(made) = self.replace(&flip.old, &flip.new) else {
                    continue;
                };
                match flip.old.len() {
                    2 => two_to_three += 1,
                    3 => three_to_two += 1,
                    _ => edge_removals += 1,
                }
                for &slot in &made {
                    set(angles, slot, self.angle(points, slot));
                    next.push(slot);
                    next.extend((0..4).filter_map(|face| self.neighbor(slot, face)));
                    let corners = self.nodes(slot);
                    for first in 0..4 {
                        for second in first + 1..4 {
                            let mut edge = [corners[first], corners[second]];
                            edge.sort_unstable();
                            edges.push((edge, slot));
                        }
                    }
                }
                edges.sort_unstable();
                edges.dedup_by_key(|&mut (edge, _)| edge);
                for (edge, slot) in edges.drain(..) {
                    next.extend(self.ring(slot, edge, MAX_RING).into_iter().flatten());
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
            after: self.smallest(angles),
            invalid_before,
            invalid_after: self.invalid(points),
            limited,
        }
    }
    /// The flip of the tetrahedron and its neighbors that does the most good, if any does.
    fn best(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        slot: usize,
        bounds: Bounds,
    ) -> Option<Change> {
        let corners = self.nodes(slot);
        let mut best: Option<Change> = None;
        let mut consider = |flip: Option<Change>| {
            if let Some(flip) = flip
                && flip.gain > MARGIN
                && best.as_ref().is_none_or(|best| flip.gain > best.gain)
            {
                best = Some(flip);
            }
        };
        for opposite in 0..4 {
            consider(self.two_to_three(points, angles, slot, opposite, bounds));
        }
        for first in 0..4 {
            for second in first + 1..4 {
                consider(self.remove_edge(
                    points,
                    angles,
                    slot,
                    [corners[first], corners[second]],
                    bounds,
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
        bounds: Bounds,
    ) -> Option<Change> {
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
        if !self.any_invalid(points, &[slot, across]) && !crosses(points, [a, b, c], apex, other) {
            return None;
        }
        self.flip_of(
            points,
            angles,
            bounds,
            vec![slot, across],
            vec![
                [a, b, apex, other],
                [b, c, apex, other],
                [c, a, apex, other],
            ],
        )
    }
    /// The flip that takes out `old` and puts in `new`, with each of the new tetrahedra turned
    /// to the way that the old ones are, if they all are one way and can be flipped.
    fn flip_of(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        bounds: Bounds,
        old: Vec<usize>,
        mut new: Vec<[usize; 4]>,
    ) -> Option<Change> {
        let way = self.way(points, &old)?;
        for corners in &mut new {
            match orientation(points, *corners) {
                Ordering::Equal => return None,
                found if found != way => corners.swap(0, 1),
                _ => {}
            }
        }
        if self.any_invalid(points, &old) && !self.fits(&old, &new) {
            return None;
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
        let caps = self.caps(points, &old, bounds);
        if new
            .iter()
            .any(|&corners| !caps.admits(corners.map(|node| &points[node])))
        {
            return None;
        }
        Some(Change {
            old,
            new,
            gain: after - before,
        })
    }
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
