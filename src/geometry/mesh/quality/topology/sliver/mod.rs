#[cfg(test)]
mod test;

use super::adjacency::{Tetrahedra, face};
use crate::{
    geometry::{
        Coordinates,
        mesh::{Mesh, MeshError},
    },
    hash::FxHashSet,
    math::{Quantity, Tensor},
    units::{Angle, Length},
};

/// What [`Mesh::remove_surface_slivers`] did.
#[derive(Debug, PartialEq)]
pub struct SliverReport {
    /// The number of tetrahedra taken out.
    pub removed: usize,
    /// The farthest that the surface was moved by taking out one of them.
    pub moved: Quantity<Length>,
    /// The smallest dihedral angle of the mesh before.
    pub before: Quantity<Angle>,
    /// The smallest dihedral angle of the mesh after.
    pub after: Quantity<Angle>,
}

impl Mesh<3> {
    /// Takes out the slivers on the surface of the mesh,[^1] which changes the triangles of the
    /// surface, and returns what was done.
    ///
    /// A tetrahedron is taken out if it has two faces on the surface and no other edge on it, so
    /// the surface goes across its other two faces and stays closed, with the same nodes, and if
    /// its smallest dihedral angle is under `below`. The edge that the two faces on the surface
    /// share is replaced by the edge that the other two share, and the surface moves no farther
    /// than the distance between those edges, which must be no more than `tolerance`. No two of
    /// those taken out share a node, so what they move does not add up, and a tetrahedron is
    /// left if a side set names it, or if the tetrahedron across one of its faces is in another
    /// block. The worst tetrahedra are taken first.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    ///
    /// [^1]: S.-W. Cheng, T. K. Dey, H. Edelsbrunner, M. A. Facello and S.-H. Teng, [J. ACM **47**, 883 (2000)](https://doi.org/10.1145/355483.355487).
    pub fn remove_surface_slivers(
        &mut self,
        tolerance: Quantity<Length>,
        below: Quantity<Angle>,
    ) -> Result<SliverReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let angles = tetrahedra.angles(self.coordinates());
        let report = tetrahedra.remove_slivers(
            self.coordinates(),
            &angles,
            tolerance,
            below,
            &mut FxHashSet::default(),
        );
        if report.removed > 0 {
            tetrahedra.rebuild(self);
        }
        Ok(report)
    }
}

impl Tetrahedra {
    /// Takes out flat tetrahedra on the surface that the surface can move no farther than
    /// `tolerance` for, which have a smallest dihedral angle under `below`, worst first.
    pub(super) fn remove_slivers(
        &mut self,
        points: &Coordinates<3>,
        angles: &[Quantity<Angle>],
        tolerance: Quantity<Length>,
        below: Quantity<Angle>,
        touched: &mut FxHashSet<usize>,
    ) -> SliverReport {
        let before = self.smallest(angles);
        let mut surface = self.surface_edges();
        let mut candidates: Vec<(f64, usize)> = self
            .slots()
            .map(|slot| (angles[slot].value(), slot))
            .filter(|&(angle, _)| angle < below.value())
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut removed, mut moved) = (0, Length::meters(0.0));
        for (_, slot) in candidates {
            let corners = self.nodes(slot);
            if self.is_frozen(slot) || corners.iter().any(|node| touched.contains(node)) {
                continue;
            }
            let block = self.block(slot);
            if (0..4)
                .filter_map(|opposite| self.neighbor(slot, opposite))
                .any(|across| self.block(across) != block)
            {
                continue;
            }
            let outer: Vec<usize> = (0..4)
                .filter(|&opposite| self.neighbor(slot, opposite).is_none())
                .collect();
            let [first, second] = outer[..] else { continue };
            let inner = sorted([corners[first], corners[second]]);
            if surface.contains(&inner) {
                continue;
            }
            let mut others = (0..4)
                .filter(|&corner| corner != first && corner != second)
                .map(|corner| corners[corner]);
            let (Some(third), Some(fourth)) = (others.next(), others.next()) else {
                continue;
            };
            let Some(distance) = gap(points, inner, [third, fourth]) else {
                continue;
            };
            if distance > tolerance {
                continue;
            }
            self.remove(slot);
            surface.insert(inner);
            touched.extend(corners);
            removed += 1;
            moved = Quantity::max(moved, distance);
        }
        SliverReport {
            removed,
            moved,
            before,
            after: self.smallest(angles),
        }
    }
    /// The edges of the faces on the surface.
    fn surface_edges(&self) -> FxHashSet<[usize; 2]> {
        let mut edges = FxHashSet::default();
        for slot in self.slots() {
            for opposite in 0..4 {
                if self.neighbor(slot, opposite).is_none() {
                    let [a, b, c] = face(&self.nodes(slot), opposite);
                    edges.extend([[a, b], [a, c], [b, c]]);
                }
            }
        }
        edges
    }
}

fn sorted([a, b]: [usize; 2]) -> [usize; 2] {
    [a.min(b), a.max(b)]
}

/// The distance between two edges that share no node, if the points of each that are closest to
/// the other are inside it, as they are for the edges of a quadrilateral seen as its diagonals.
fn gap(
    points: &Coordinates<3>,
    [a, b]: [usize; 2],
    [c, d]: [usize; 2],
) -> Option<Quantity<Length>> {
    let first = &points[b] - &points[a];
    let second = &points[d] - &points[c];
    let between = &points[c] - &points[a];
    let (length, cosine, other) = (
        first.full_contraction(&first),
        first.full_contraction(&second),
        second.full_contraction(&second),
    );
    let determinant = length * other - cosine * cosine;
    if determinant <= 1e-12 * length * other {
        return None;
    }
    let (onto_first, onto_second) = (
        between.full_contraction(&first),
        between.full_contraction(&second),
    );
    let along_first = (onto_first * other - onto_second * cosine) / determinant;
    let along_second = (onto_first * cosine - onto_second * length) / determinant;
    let inside = |part: f64| part > 0.0 && part < 1.0;
    (inside(along_first) && inside(along_second))
        .then(|| (between + second * along_second - first * along_first).norm())
}
