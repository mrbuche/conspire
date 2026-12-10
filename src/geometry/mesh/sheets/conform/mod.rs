#[cfg(test)]
mod test;

use super::peel::PeeledSheets;
use crate::geometry::mesh::{
    Connectivity, Fitting, Interfaces, Mesh, Tessellation, buffer::manifold_boundary,
};

impl Mesh<3> {
    /// Adds a layer of elements to the outside of the mesh and to each side of the faces between
    /// its blocks, and fits them to the outside of the materials and the surfaces between them.
    ///
    /// This is [`buffer_hexes`](Self::buffer_hexes) or [`buffer_tets`](Self::buffer_tets) for any
    /// number of materials, and gives their mesh with one, labelled. The label of each block is
    /// the index of its material among the interfaces, as when the mesh comes from
    /// [`Interfaces::trim`]. The blocks are all hexahedra or all tetrahedra.
    ///
    /// The mesh is first cleared of what cannot be given a layer, as the buffers do, with
    /// [`restrict`](Self::restrict) for hexahedra and by dropping the tetrahedra that pinch the
    /// boundary, and pinches between materials are relabeled away, see
    /// [`Mesh::resolve_pinches`]. It is then peeled, with the outer layer of each material inside
    /// it. The outside is fitted to the [`exterior`](Interfaces::exterior) and the middle of each
    /// sheet between two materials to the surface between them, and to that one alone, so that it
    /// cannot snap to another. Under [`Fitting::Snap`] the nodes of the outside are projected onto
    /// the exterior.
    ///
    /// With several materials, [`Fitting::Snap`] can leave flat elements where a surface between
    /// materials meets the outside, which [`Fitting::Soft`] has not been seen to do.
    ///
    /// The node, side and element sets are dropped. It fails where the mesh cannot be peeled, see
    /// [`Mesh::resolve_pinches`], where the materials have no exterior, or where two materials of
    /// a sheet have no surface between them, and it may have changed the mesh when it does.
    pub fn conform(
        &mut self,
        interfaces: &Interfaces,
        fitting: Fitting,
    ) -> Result<(), &'static str> {
        self.conform_layers(interfaces, fitting, 1)
    }
    /// Deforms the mesh as [`conform`](Self::conform) does, with `layers` layers of elements on
    /// each side of every surface.
    ///
    /// The thickness of the layers is not prescribed: the fit moves the nodes between them as it
    /// does any other node, for the quality of the elements. More layers take more room from the
    /// elements around the surface, and thin tetrahedra lower the least quality of a mesh of them.
    ///
    /// It fails as [`conform`](Self::conform) does, and where `layers` is zero.
    pub fn conform_layers(
        &mut self,
        interfaces: &Interfaces,
        fitting: Fitting,
        layers: usize,
    ) -> Result<(), &'static str> {
        let exterior = interfaces.exterior()?;
        let labels = self
            .block_labels()
            .ok_or("every block needs a label")?
            .to_vec();
        if matches!(
            self.connectivities().first(),
            Some(Connectivity::Tetrahedral(_))
        ) {
            manifold_boundary(self)?;
        } else {
            self.restrict()?;
        }
        self.resolve_pinches()?;
        let PeeledSheets {
            mut mesh,
            sheets,
            free,
            boundary,
        } = self.peel(layers, &labels)?;
        let between: Vec<(Tessellation, Vec<Vec<usize>>)> = sheets
            .into_iter()
            .filter_map(|((higher, lower), faces)| {
                lower.map(|lower| {
                    interfaces
                        .between(higher, lower)
                        .map(|surface| (surface, faces))
                })
            })
            .collect::<Result<_, _>>()?;
        let patches: Vec<(&Tessellation, Vec<Vec<usize>>)> = between
            .iter()
            .map(|(surface, faces)| (surface, faces.clone()))
            .collect();
        mesh.fit_to(&free, &free[..boundary], exterior, &patches, fitting)?;
        *self = mesh;
        Ok(())
    }
}
