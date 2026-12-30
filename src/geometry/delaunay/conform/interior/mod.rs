#[cfg(test)]
mod test;

use super::{
    super::DelaunayError, Boundary, ConformReport, Constraints, Delaunay, FacetReport, Facets,
    Interior, InteriorReport,
};
use crate::geometry::mesh::{Mesh, Watertight};

/// What [`Delaunay::refined_mesh`] is to do beyond filling a surface, each part of which is done
/// only if it is asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshRefinement {
    /// How the triangles on the surface are to be refined.
    pub facets: Option<Facets>,
    /// Where points are to be added inside.
    pub interior: Option<Interior>,
}

/// What [`Delaunay::refined_mesh`] did, with a report for each part that was asked for.
#[derive(Debug, Default, PartialEq)]
pub struct MeshRefinementReport {
    /// What was done to the facets.
    pub facets: Option<FacetReport>,
    /// What was done inside.
    pub interior: Option<InteriorReport>,
}

impl Delaunay<3> {
    /// A mesh of the tetrahedra that fill a surface, with every triangle of every
    /// [facet](super::Conformity) of the surface among their faces,[^1] where node `i` of the
    /// surface is node `i` of the mesh, followed by the points added on its segments.
    ///
    /// The nodes of the surface are triangulated, its segments are split as
    /// [`conform`](Self::conform) does, with the limit on points that it has, and the facets are
    /// recovered by replacing the tetrahedra that pass through them.[^2] What is kept is what is
    /// reached from outside by crossing the surface an odd number of times, so that the hollow
    /// within a shell is left out. No points are added inside, and tetrahedra can be far from
    /// regular. The report is that of the splitting.
    ///
    /// The points added on a segment are exactly on it in every decision, but their coordinates are
    /// rounded, which can leave a very flat tetrahedron inverted or flat where its nodes now are.
    /// Those are taken out by flips, as [`flip_tetrahedra`](Mesh::flip_tetrahedra) does it, and
    /// the [report](ConformReport::repair) says if there were any and whether any are left.
    ///
    /// The errors are [`Unsupported`](DelaunayError::Unsupported) for [`Boundary::Features`],
    /// [`Duplicate`](DelaunayError::Duplicate) or [`Flat`](DelaunayError::Flat) for nodes that
    /// cannot be triangulated, and [`Unrecovered`](DelaunayError::Unrecovered) for a triangle that
    /// could not be made a face. A segment that the points allowed were not enough to make up of
    /// edges with no point in their diametral spheres is
    /// [`UnrecoveredSegment`](DelaunayError::UnrecoveredSegment), even
    /// where its facets might have been recovered.
    ///
    /// [^1]: L. Diazzi, D. Panozzo, A. Vaxman and M. Attene, [ACM Trans. Graph. **42**, 181 (2023)](https://doi.org/10.1145/3618352).
    /// [^2]: J. R. Shewchuk, Proc. 11th Int. Meshing Roundtable, 193 (2002).
    pub fn conforming_mesh(
        surface: &Watertight,
        boundary: Boundary,
        points: usize,
    ) -> Result<(Mesh<3>, ConformReport), DelaunayError> {
        Self::filled(surface, boundary, points, MeshRefinement::default(), false)
            .map(|(mesh, report, _)| (mesh, report))
    }
    /// A mesh of the tetrahedra that fill a surface, as [`conforming_mesh`](Self::conforming_mesh)
    /// makes, refined as [`MeshRefinement`] asks: first the triangles on the surface, as
    /// [`Facets`] describes, and then what is inside, as [`Interior`] describes.
    ///
    /// Node `i` of the surface is node `i` of the mesh, followed by the points added on its
    /// segments, then those added to its facets and their segments, and then those added inside.
    /// The points added are exactly on the surface in every decision, so every
    /// [facet](super::Conformity) of the surface is still made up of faces of the tetrahedra, though
    /// their coordinates are rounded, which changes the area and volume computed in floating point by
    /// as much.
    ///
    /// Without the facets being refined, a tetrahedron cannot be much better than the triangles of
    /// the surface under it: where those are long and thin, or where the center of a tetrahedron is
    /// refused for another reason, tetrahedra are left that are too large, as the
    /// [report](InteriorReport::left) says. There is no other place for a point in them, so a size
    /// much smaller than the surface's can leave thousands. Refining the facets leaves thin
    /// triangles only where the surface has sharp corners, or where it is limited.
    ///
    /// Tetrahedra that rounding leaves inverted or flat are taken out as
    /// [`conforming_mesh`](Self::conforming_mesh) takes them out, but points can be added for
    /// those that flips do not reach, which are after all others. The
    /// [report](ConformReport::repair) says if there were any and whether any are left.
    ///
    /// Tetrahedra can still be flat, with dihedral angles near zero, whatever is asked. Raising
    /// them is what [`improve_tetrahedra`](Mesh::improve_tetrahedra) does, which leaves the surface
    /// as it is unless it is told otherwise, and is left to be called on the mesh that is returned.
    ///
    /// The errors are those of [`conforming_mesh`](Self::conforming_mesh), where refining the
    /// facets can also leave a segment encroached that cannot be split, and
    /// [`Invalid`](DelaunayError::Invalid) for a ratio of the facets below the square root of two,
    /// or for a ratio, a spacing or a uniform size of the interior that is not positive and finite.
    pub fn refined_mesh(
        surface: &Watertight,
        boundary: Boundary,
        points: usize,
        refinement: MeshRefinement,
    ) -> Result<(Mesh<3>, ConformReport, MeshRefinementReport), DelaunayError> {
        Self::filled(surface, boundary, points, refinement, true)
    }
    fn filled(
        surface: &Watertight,
        boundary: Boundary,
        points: usize,
        MeshRefinement { facets, interior }: MeshRefinement,
        insert: bool,
    ) -> Result<(Mesh<3>, ConformReport, MeshRefinementReport), DelaunayError> {
        if facets.is_some_and(|facets| !facets.is_valid())
            || interior.is_some_and(|interior| !interior.is_valid())
        {
            return Err(DelaunayError::Invalid);
        }
        let nodes = surface.mesh().coordinates();
        let mut delaunay = Self::try_from(nodes.clone())?;
        let mut report = delaunay.conform(surface, boundary, points)?;
        let constraints = Constraints::of(surface.faces(), nodes);
        if let Some(&segment) = report.unrecovered.first() {
            return Err(DelaunayError::UnrecoveredSegment(segment));
        }
        let facets = facets
            .map(|facets| delaunay.refine_facets(&constraints, facets))
            .transpose()?;
        let protected = delaunay.recover(&constraints)?;
        let (interior, inside) = match interior {
            Some(interior) => {
                let walls = delaunay.walls(&constraints);
                let mut sizes = interior.sizes(&delaunay, &walls);
                let report = delaunay.refine_inside(&walls, &mut sizes, interior);
                let inside = delaunay.enclosed(&delaunay.marks(&walls));
                (Some(report), inside)
            }
            None => (None, delaunay.enclosed(&protected)),
        };
        let mut mesh = delaunay.keep(|_, element| inside[element]);
        report.repair = mesh
            .repair_tetrahedra(insert)
            .expect("the mesh is not of tetrahedra that meet face to face");
        Ok((mesh, report, MeshRefinementReport { facets, interior }))
    }
    /// Whether each tetrahedron is reached from outside the convex hull by crossing protected
    /// faces an odd number of times.
    pub(super) fn enclosed(&self, protected: &[[bool; 4]]) -> Vec<bool> {
        let mut enclosed: Vec<Option<bool>> = (0..self.len())
            .map(|simplex| self.infinite(simplex).map(|_| false))
            .collect();
        let mut waiting: Vec<usize> = (self.elements..self.len()).collect();
        while let Some(simplex) = waiting.pop() {
            let here = enclosed[simplex] == Some(true);
            (0..4).for_each(|slot| {
                let neighbor = self.neighbors(simplex)[slot];
                if enclosed[neighbor].is_none() {
                    enclosed[neighbor] = Some(here ^ protected[simplex][slot]);
                    waiting.push(neighbor)
                }
            })
        }
        enclosed
            .into_iter()
            .map(|side| side == Some(true))
            .collect()
    }
}
