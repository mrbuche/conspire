mod oracle;
mod patch;
mod sweep;

use self::oracle::Oracle;
use crate::{
    geometry::{
        Coordinate, Direction,
        mesh::{Mesh, Tessellation},
    },
    math::{FxHashSet, Quantity, Scalar},
    units::Area,
};

type Target = (Coordinate<3>, Direction<3>, Quantity<Area>);

type CornerTable = [(usize, [usize; 3])];

/// Faces, and the surface they alone are attracted to.
type Patch<'a> = (&'a Tessellation, Vec<Vec<usize>>);

const SNAP_SWEEPS: usize = 6;
const STAGNATION: Scalar = 5.0e-4;
pub(in crate::geometry::mesh) const SWEEPS: usize = 50;
const TOLERANCE: Scalar = 1.0e-3;
const WINDOW: usize = 3;

/// Constraint on how fitted nodes approach the target surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fitting {
    /// The nodes settle wherever the quality and fit energies balance.
    Soft,
    /// The nodes settle as above, but the boundary is then projected onto the
    /// surface, after which the rest relax.
    Snap,
}

impl Mesh<3> {
    /// Fits the boundary of the mesh to the target, and the faces of each of
    /// the interfaces within it to the surface of their own.
    ///
    /// Under [`Fitting::Snap`] only the `boundary` nodes are projected, onto
    /// the target, and the interfaces keep attracting while the rest relax.
    pub(crate) fn fit_to(
        &mut self,
        free: &[usize],
        boundary: &[usize],
        target: &Tessellation,
        interfaces: &[Patch],
        fitting: Fitting,
    ) -> Result<(), &'static str> {
        let sweeps = match fitting {
            Fitting::Soft => SWEEPS,
            Fitting::Snap => SNAP_SWEEPS,
        };
        let mut patches = vec![(target, self.exterior_faces())];
        patches.extend_from_slice(interfaces);
        self.fit_patches(free, &patches, sweeps)?;
        if let Fitting::Snap = fitting {
            self.project(target, boundary)?;
            let pinned: FxHashSet<usize> = boundary.iter().copied().collect();
            let interior: Vec<usize> = free
                .iter()
                .copied()
                .filter(|node| !pinned.contains(node))
                .collect();
            self.fit_patches(&interior, &patches, SWEEPS)?;
        }
        Ok(())
    }
    pub(crate) fn project(
        &mut self,
        target: &Tessellation,
        nodes: &[usize],
    ) -> Result<(), &'static str> {
        let surface = target.mesh();
        let surface_coordinates = surface.coordinates();
        let elements: Vec<&[usize]> = surface.connectivities().iter().flatten().collect();
        let bvh = target.bvh();
        let coordinates = &mut self.coordinates;
        nodes.iter().try_for_each(|&node| {
            let (point, _) = bvh
                .closest_point(&coordinates[node], surface_coordinates, &elements)
                .ok_or("empty tessellation")?;
            coordinates[node] = point;
            Ok(())
        })
    }
}
