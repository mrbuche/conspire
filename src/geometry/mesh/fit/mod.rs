mod oracle;
mod patch;
mod sweep;
mod target;

pub use self::target::FitTarget;

use self::oracle::TessellationOracle;
use crate::{
    geometry::{
        Coordinate, Direction,
        mesh::{Mesh, Tessellation},
        oracle::SurfaceOracle,
    },
    math::{FxHashSet, Quantity, Scalar},
    units::Area,
};

type Target = (Coordinate<3>, Direction<3>, Quantity<Area>);

type CornerTable = [(usize, [usize; 3])];

/// Faces, and the surface they alone are attracted to.
type Patch<'a, S> = (&'a S, Vec<Vec<usize>>);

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
        interfaces: &[Patch<Tessellation>],
        fitting: Fitting,
    ) -> Result<(), &'static str> {
        let target = TessellationOracle::new(target);
        let between = interfaces
            .iter()
            .map(|&(surface, _)| TessellationOracle::new(surface))
            .collect::<Vec<_>>();
        let between = between
            .iter()
            .zip(interfaces)
            .map(|(surface, (_, faces))| (surface, faces.clone()))
            .collect::<Vec<_>>();
        self.fit_to_oracles(free, boundary, &target, &between, fitting)
    }
    /// As [`fit_to`](Self::fit_to), with the surfaces given by what answers for them.
    pub(crate) fn fit_to_oracles<S>(
        &mut self,
        free: &[usize],
        boundary: &[usize],
        target: &S,
        interfaces: &[Patch<S>],
        fitting: Fitting,
    ) -> Result<(), &'static str>
    where
        S: SurfaceOracle + Sync,
    {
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
            let interior = free
                .iter()
                .copied()
                .filter(|node| !pinned.contains(node))
                .collect::<Vec<_>>();
            self.fit_patches(&interior, &patches, SWEEPS)?;
        }
        Ok(())
    }
    pub(crate) fn project<S>(&mut self, target: &S, nodes: &[usize]) -> Result<(), &'static str>
    where
        S: SurfaceOracle,
    {
        let coordinates = &mut self.coordinates;
        nodes.iter().try_for_each(|&node| {
            coordinates[node] = target
                .project(&coordinates[node])
                .ok_or("the surface has no nearest point")?
                .point;
            Ok(())
        })
    }
}
