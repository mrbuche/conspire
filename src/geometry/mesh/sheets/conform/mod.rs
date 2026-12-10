#[cfg(test)]
mod test;

use super::peel::PeeledSheets;
use crate::geometry::mesh::{Interfaces, Mesh, Tessellation, fit::SWEEPS};

impl Mesh<3> {
    /// Deforms the mesh so that the faces between its blocks lie on the surfaces between the
    /// materials of the interfaces.
    ///
    /// The label of each block is the index of its material among the interfaces, as when the
    /// mesh comes from [`Mesh::from_partition`] or [`Mesh::from_partition_tets`] of the solids the
    /// interfaces are of, or from [`Mesh::label_by_partition`]. The blocks are all hexahedra or
    /// all tetrahedra. Pinches are relabeled away first, see
    /// [`Mesh::resolve_pinches`], then the mesh is peeled along every sheet between blocks, with
    /// one layer of elements on each side, and the middle of each is fitted to the surface between
    /// its two materials, and to that one alone, so that it cannot snap to another. The nodes on
    /// the boundary of the mesh stay where they are.
    ///
    /// The node, side and element sets are dropped. It fails where the mesh cannot be peeled, see
    /// [`Mesh::resolve_pinches`], or where two materials of a sheet have no surface between them.
    pub fn conform(&mut self, interfaces: &Interfaces) -> Result<(), &'static str> {
        self.conform_layers(interfaces, 1)
    }
    /// Deforms the mesh as [`conform`](Self::conform) does, with `layers` layers of elements on
    /// each side of every surface between the materials.
    ///
    /// The thickness of the layers is not prescribed: the fit moves the nodes between them as it
    /// does any other node, for the quality of the elements. More layers take more room from the
    /// elements around the surface, and thin tetrahedra lower the least quality of a mesh of them.
    ///
    /// It fails as [`conform`](Self::conform) does, and where `layers` is zero.
    pub fn conform_layers(
        &mut self,
        interfaces: &Interfaces,
        layers: usize,
    ) -> Result<(), &'static str> {
        self.resolve_pinches()?;
        let PeeledSheets {
            mut mesh,
            sheets,
            free,
        } = self.peel(layers, &[])?;
        let targets: Vec<Tessellation> = sheets
            .iter()
            .map(|&((higher, lower), _)| {
                lower
                    .ok_or("a boundary sheet has no surface to fit")
                    .and_then(|lower| interfaces.between(higher, lower))
            })
            .collect::<Result<_, _>>()?;
        let patches: Vec<(&Tessellation, Vec<Vec<usize>>)> = targets
            .iter()
            .zip(sheets)
            .map(|(target, (_, faces))| (target, faces.iter().map(|face| face.to_vec()).collect()))
            .collect();
        mesh.fit_patches(&free, &patches, SWEEPS)?;
        *self = mesh;
        Ok(())
    }
}
