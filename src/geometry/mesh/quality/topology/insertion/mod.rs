#[cfg(test)]
mod test;

mod cavity;

use super::invalid::InvalidTetrahedra;
use super::{
    adjacency::{Tetrahedra, face},
    change::set,
    size::Bounds,
};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::{Mesh, MeshError},
    },
    math::{CrossProduct, Quantity, Tensor, TensorVec},
    units::{Angle, Length},
};
use core::iter::once;

/// How far in from a surface face that a node is tried, as parts of the longest edge of the face.
const INWARD: [f64; 3] = [0.15, 0.3, 0.6];

/// What [`Mesh::insert_vertices`] did.
#[derive(Debug, PartialEq)]
pub struct InsertionReport {
    /// The number of nodes put in.
    pub inserted: usize,
    /// The smallest dihedral angle of the mesh before.
    pub before: Quantity<Angle>,
    /// The smallest dihedral angle of the mesh after.
    pub after: Quantity<Angle>,
    /// The inverted and flat tetrahedra there were before.
    pub invalid_before: InvalidTetrahedra,
    /// Those that could not be taken out.
    pub invalid_after: InvalidTetrahedra,
}

/// What the tetrahedra around a node that is put in may not be: with an edge shorter than the
/// shortest there was, or, unless those they take the place of are, with a larger circumradius.
#[derive(Clone, Copy)]
struct Limits {
    /// The square of the length of the shortest edge.
    shortest: f64,
    /// How large the tetrahedra can be.
    bounds: Bounds,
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

impl Mesh<3> {
    /// Puts new nodes into the mesh where that raises the smallest dihedral angle, taking the
    /// worst tetrahedra first, and returns what was done.
    ///
    /// The tetrahedra with a smallest dihedral angle under `below` are gone through once, so no
    /// more nodes are put in than there are of them. For each, points at its middle
    /// and at the middles of its edges are tried, and, where it has faces on the boundary, points
    /// in from them, since one that lies against a gently curved surface is as flat at its middle
    /// as at its edges. The tetrahedra around a point are grown into a
    /// cavity, and the cavity is filled by the tetrahedra that join its faces to the point, if
    /// the worst of those is better than the worst of those taken out. This is how a point is put
    /// into a Delaunay triangulation,[^1]<sup>,</sup>[^2] except that the cavity is grown by the tetrahedra
    /// that it would make, and not by whether the point is inside their spheres. The surface is left as it
    /// is and no node is taken out, and no edge is made that is shorter than the shortest there was.
    /// A cavity does not take in a tetrahedron that a side set names, or cross from one block of
    /// the mesh to another. New nodes are after the others, with node labels after the largest,
    /// if the nodes are labeled, and the new tetrahedra are labeled as for the flips.
    ///
    /// No tetrahedron is made with a circumradius larger than the largest that the mesh has, unless
    /// those that it takes the place of have a larger one.
    ///
    /// An inverted or flat tetrahedron is gone through too, and taken out, as
    /// [`flip_tetrahedra`](Mesh::flip_tetrahedra) says, whatever `below` is.
    /// What replaces it may be of any size, though its edges are limited as for any other.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    ///
    /// [^1]: A. Bowyer, [Comput. J. **24**, 162 (1981)](https://doi.org/10.1093/comjnl/24.2.162).
    /// [^2]: D. F. Watson, [Comput. J. **24**, 167 (1981)](https://doi.org/10.1093/comjnl/24.2.167).
    pub fn insert_vertices(
        &mut self,
        below: Quantity<Angle>,
    ) -> Result<InsertionReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let mut points = self.coordinates().clone();
        let bounds = Bounds::size(tetrahedra.largest_circumradius(&points));
        let mut angles = tetrahedra.angles(&points);
        let report = tetrahedra.insert(&mut points, &mut angles, below, bounds);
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
        angles: &mut Vec<Quantity<Angle>>,
        below: Quantity<Angle>,
        bounds: Bounds,
    ) -> InsertionReport {
        let before = self.smallest(angles);
        let invalid_before = self.invalid(points);
        let limits = Limits {
            shortest: self.shortest_edge(points, self.slots()),
            bounds,
        };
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
            let Some(insertion) = self.insertion(points, angles, slot, limits) else {
                continue;
            };
            let Ok(made) = self.replace(&insertion.old, &insertion.new) else {
                continue;
            };
            points.push(insertion.point);
            inserted += 1;
            for slot in made {
                set(angles, slot, self.angle(points, slot));
            }
        }
        InsertionReport {
            inserted,
            before,
            after: self.smallest(angles),
            invalid_before,
            invalid_after: self.invalid(points),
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
        let inward = self.inward(points, slot, &middle);
        once(middle)
            .chain(edges.map(|(first, second)| (corners[first] + corners[second]) * 0.5))
            .chain(inward)
            .filter_map(|point| self.grow(points, angles, slot, point, way, limits))
            .reduce(|best, next| if next.gain > best.gain { next } else { best })
    }
    /// The points in from each face of a tetrahedron that is on the boundary, at distances from
    /// its middle along the normal of the face.
    fn inward(
        &self,
        points: &Coordinates<3>,
        slot: usize,
        middle: &Coordinate<3>,
    ) -> Vec<Coordinate<3>> {
        let nodes = self.nodes(slot);
        (0..4)
            .filter(|&opposite| self.neighbor(slot, opposite).is_none())
            .flat_map(|opposite| {
                let [a, b, c] = face(&nodes, opposite).map(|node| &points[node]);
                let normal = (b - a).cross(c - a).normalized();
                let longest = [b - a, c - b, a - c]
                    .iter()
                    .map(|edge| edge.norm())
                    .fold(Quantity::<Length>::default(), Quantity::max);
                let into = if &normal * (&points[nodes[opposite]] - a) < Quantity::default() {
                    -longest
                } else {
                    longest
                };
                INWARD.map(|part| middle + &normal * (into * part))
            })
            .collect()
    }
}
