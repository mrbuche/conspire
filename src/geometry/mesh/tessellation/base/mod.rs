#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinates, Directions,
        bvh::BoundingVolumeHierarchy,
        mesh::{
            Connectivity, Mesh,
            smooth::Smoothing,
            tessellation::{
                D, Flat, Normals, Tessellation, features::Features, interior::Interior,
            },
        },
    },
    math::{FxHashMap, Quantity, Scalar, Tensor, TensorVec},
    units::Length,
};
use core::array::from_fn;
use std::sync::OnceLock;

const WELD_TOLERANCE: Scalar = 1e-6;

impl Tessellation {
    /// The faces and their nodes.
    pub fn mesh(&self) -> &Mesh<D> {
        &self.mesh
    }
    /// The outward unit normal of each face, in the blocks of the mesh.
    pub fn normals(&self) -> &Normals {
        &self.normals
    }
    /// The hierarchy that finds the faces near or along a query, built when first asked for.
    pub fn bvh(&self) -> &BoundingVolumeHierarchy<D> {
        self.bvh
            .get_or_init(|| BoundingVolumeHierarchy::from(&self.mesh))
    }
    /// The faces of every block as one list, each by its three nodes, in the order that the
    /// hierarchy and [`Self::flat_normals`] index them.
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.flat().faces
    }
    /// The normals of every block as one list, in the order of [`Self::faces`].
    pub fn flat_normals(&self) -> &Directions<D> {
        &self.flat().normals
    }
    fn flat(&self) -> &Flat {
        self.flat.get_or_init(|| Flat {
            faces: self
                .mesh
                .connectivities()
                .iter()
                .flatten()
                .map(|face| [face[0], face[1], face[2]])
                .collect(),
            normals: self.normals.iter().flatten().cloned().collect(),
        })
    }
    /// Whether points are inside, known for those that no face is near, built when first asked for.
    pub(super) fn interior(&self) -> &Interior {
        self.interior.get_or_init(|| Interior::of(self))
    }
    /// The edges and corners where the surface turns sharply, found when first asked for.
    pub fn features(&self) -> &Features {
        self.features.get_or_init(|| Features::of(self))
    }
    /// Smooths the surface, which changes its normals and what is found from it.
    pub fn smooth(&mut self, smoothing: Smoothing) -> Result<(), &'static str> {
        self.mesh.smooth(smoothing)?;
        self.refresh();
        Ok(())
    }
    /// Smooths the surface with the nodes that coincide, to a millionth of its diagonal, moving
    /// together, so that a seam between faces that do not share nodes stays closed.
    pub fn smooth_welded(&mut self, smoothing: Smoothing) -> Result<(), &'static str> {
        self.smooth_welded_with_tolerance(smoothing, self.diagonal() * WELD_TOLERANCE)
    }
    pub(super) fn diagonal(&self) -> Quantity<Length> {
        let coordinates = self.mesh.coordinates();
        if coordinates.is_empty() {
            return Quantity::default();
        }
        let [minimum, maximum] = coordinates.bounding_box().into();
        (maximum - minimum).norm()
    }
    pub(crate) fn smooth_welded_with_tolerance(
        &mut self,
        smoothing: Smoothing,
        tolerance: Quantity<Length>,
    ) -> Result<(), &'static str> {
        let mut representatives = Vec::with_capacity(self.mesh.number_of_nodes());
        let mut anchors: FxHashMap<[i64; D], Vec<usize>> = FxHashMap::default();
        let mut welded = Coordinates::new();
        for point in self.mesh.coordinates() {
            let cell = from_fn(|axis| (point[axis] / tolerance).floor().value() as i64);
            let mut representative = None;
            'search: for dz in -1i64..=1 {
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        if let Some(indices) =
                            anchors.get(&[cell[0] + dx, cell[1] + dy, cell[2] + dz])
                        {
                            for &index in indices {
                                if (point - &welded[index]).norm() <= tolerance {
                                    representative = Some(index);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            representatives.push(representative.unwrap_or_else(|| {
                let index = welded.len();
                welded.push(point.clone());
                anchors.entry(cell).or_default().push(index);
                index
            }));
        }
        let triangles = match &self.mesh.connectivities()[0] {
            Connectivity::Triangular(triangles) => triangles
                .iter()
                .map(|&[a, b, c]| [representatives[a], representatives[b], representatives[c]])
                .collect::<Vec<_>>(),
            _ => panic!(),
        };
        let mut mesh = Mesh::from((vec![Connectivity::Triangular(triangles.into())], welded));
        mesh.smooth(smoothing)?;
        let smoothed = mesh.coordinates();
        self.mesh
            .coordinates
            .iter_mut()
            .zip(&representatives)
            .for_each(|(point, &representative)| *point = smoothed[representative].clone());
        self.refresh();
        Ok(())
    }
    fn refresh(&mut self) {
        self.normals = self.mesh.normals();
        self.bvh = OnceLock::new();
        self.features = OnceLock::new();
        self.flat = OnceLock::new();
        self.interior = OnceLock::new();
    }
}
