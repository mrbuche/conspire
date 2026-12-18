#[cfg(test)]
mod test;

use super::{super::DelaunayError, Boundary, ConformReport, Constraints, Delaunay};
use crate::geometry::mesh::{Mesh, Watertight};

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
    /// rounded, so a very flat tetrahedron can have a volume computed in floating point that is not
    /// positive.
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
        let nodes = surface.mesh().coordinates();
        let mut delaunay = Self::try_from(nodes.clone())?;
        let report = delaunay.conform(surface, boundary, points)?;
        let constraints = Constraints::of(surface.faces(), nodes);
        if let Some(&segment) = report.unrecovered.first() {
            return Err(DelaunayError::UnrecoveredSegment(segment));
        }
        let protected = delaunay.recover(&constraints)?;
        let inside = delaunay.enclosed(&protected);
        Ok((delaunay.keep(|_, element| inside[element]), report))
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
