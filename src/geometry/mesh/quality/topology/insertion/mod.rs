#[cfg(test)]
mod test;

use super::{
    adjacency::Tetrahedra,
    dihedral::smallest,
    flip::{MARGIN, set},
    size::{circumradius, is_within},
};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::{Mesh, MeshError},
        predicates::orient3d,
    },
    math::{Quantity, Tensor, TensorVec},
    units::{Angle, Length},
};
use core::{cmp::Ordering, iter::once};

/// The most tetrahedra that a cavity can grow to.
const MAX_CAVITY: usize = 40;

/// The shortest that an edge to a new node can be, as a part of the shortest edge of its cavity,
/// beside being no shorter than the shortest edge of the mesh.
const SHORTEST_EDGE: f64 = 0.5;

/// What [`Mesh::insert_vertices`] did.
#[derive(Debug, PartialEq)]
pub struct InsertionReport {
    /// The number of nodes put in.
    pub inserted: usize,
    /// The smallest dihedral angle of the mesh before.
    pub before: Quantity<Angle>,
    /// The smallest dihedral angle of the mesh after.
    pub after: Quantity<Angle>,
}

/// What the tetrahedra around a node that is put in may not be: with an edge shorter than the
/// shortest there was, or, unless those they take the place of are, with a larger circumradius.
#[derive(Clone, Copy)]
struct Limits {
    /// The square of the length of the shortest edge.
    shortest: f64,
    /// The largest circumradius.
    size: Quantity<Length>,
}

/// A node to put in, with the tetrahedra taken out and put in around it.
struct Insertion {
    /// The tetrahedra taken out.
    old: Vec<usize>,
    /// The tetrahedra put in, which join the faces around the cavity to the new node.
    new: Vec<[usize; 4]>,
    /// How much better the smallest angle of those put in is than of those taken out.
    gain: Quantity<Angle>,
    /// Where the new node is.
    point: Coordinate<3>,
}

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

impl Mesh<3> {
    /// Puts new nodes into the mesh where that raises the smallest dihedral angle, taking the
    /// worst tetrahedra first, and returns what was done.
    ///
    /// The tetrahedra with a smallest dihedral angle under `below` are gone through once, so no
    /// more nodes are put in than there are of them. For each, points at its middle
    /// and at the middles of its edges are tried. The tetrahedra around a point are grown into a
    /// cavity, and the cavity is filled by the tetrahedra that join its faces to the point, if
    /// the worst of those is better than the worst of those taken out. The surface is left as it
    /// is and no node is taken out, and no edge is made that is shorter than the shortest there was.
    /// A cavity does not take in a tetrahedron that a side set
    /// names, or cross from one block of the mesh to another or from one label of its elements
    /// to another. New nodes are after the others, with node labels after the largest, if the
    /// nodes are labeled.
    ///
    /// No tetrahedron is made with a circumradius larger than the largest that the mesh has, unless
    /// those that it takes the place of have a larger one.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    pub fn insert_vertices(
        &mut self,
        below: Quantity<Angle>,
    ) -> Result<InsertionReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let mut points = self.coordinates().clone();
        let size_limit = tetrahedra.largest_circumradius(&points);
        let report = tetrahedra.insert(&mut points, below, size_limit);
        if report.inserted > 0 {
            self.put_in(points, report.inserted);
            tetrahedra.rebuild(self);
        }
        Ok(report)
    }
}

impl Tetrahedra {
    /// Puts in nodes from the tetrahedra under an angle, worst first, and returns what was done.
    pub(super) fn insert(
        &mut self,
        points: &mut Coordinates<3>,
        below: Quantity<Angle>,
        size_limit: Quantity<Length>,
    ) -> InsertionReport {
        let before = self.smallest(points);
        let limits = Limits {
            shortest: self.shortest_edge(points, self.slots()),
            size: size_limit,
        };
        let mut angles: Vec<Quantity<Angle>> = Vec::new();
        for slot in self.slots().collect::<Vec<_>>() {
            let corners = self.nodes(slot).map(|node| &points[node]);
            set(&mut angles, slot, smallest(corners));
        }
        let mut bad: Vec<usize> = self.slots().filter(|&slot| angles[slot] < below).collect();
        bad.sort_by(|&a, &b| {
            angles[a]
                .value()
                .total_cmp(&angles[b].value())
                .then(a.cmp(&b))
        });
        let mut inserted = 0;
        for slot in bad {
            if !self.is_alive(slot) || angles[slot] >= below {
                continue;
            }
            let Some(insertion) = self.insertion(points, &angles, slot, limits) else {
                continue;
            };
            let Ok(made) = self.replace(&insertion.old, &insertion.new) else {
                continue;
            };
            points.push(insertion.point);
            inserted += 1;
            for slot in made {
                let corners = self.nodes(slot).map(|node| &points[node]);
                set(&mut angles, slot, smallest(corners));
            }
        }
        InsertionReport {
            inserted,
            before,
            after: self.smallest(points),
        }
    }
    /// The square of the length of the shortest edge of some tetrahedra.
    fn shortest_edge(&self, points: &Coordinates<3>, slots: impl Iterator<Item = usize>) -> f64 {
        slots
            .flat_map(|slot| {
                let corners = self.nodes(slot);
                (0..4).flat_map(move |first| {
                    (first + 1..4).map(move |second| (corners[first], corners[second]))
                })
            })
            .map(|(a, b)| (&points[a] - &points[b]).norm_squared().value())
            .fold(f64::INFINITY, f64::min)
    }
    /// The node that does the most good when put in next to a tetrahedron, if any does.
    fn insertion(
        &self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        slot: usize,
        limits: Limits,
    ) -> Option<Insertion> {
        let way = self.way(points, &[slot])?;
        let corners = self.nodes(slot).map(|node| &points[node]);
        let middle = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
        let edges = (0..4).flat_map(|first| (first + 1..4).map(move |second| (first, second)));
        once(middle)
            .chain(edges.map(|(first, second)| (corners[first] + corners[second]) * 0.5))
            .filter_map(|point| self.grow(points, angles, slot, point, way, limits))
            .reduce(|best, next| if next.gain > best.gain { next } else { best })
    }
    /// The best cavity around a point that is grown from a tetrahedron, by taking in the one
    /// across the face that would make the worst tetrahedron with the point.
    fn grow(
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
                    let cap = self.cap(points, cavity.iter().copied(), limits.size);
                    faces
                        .iter()
                        .all(|face| is_within(circumradius(face.corners.map(at)), cap))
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
