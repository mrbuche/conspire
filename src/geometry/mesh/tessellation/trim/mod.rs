#[cfg(test)]
mod test;

use super::NORMALIZED_DIRECTIONS;
use crate::{
    geometry::{
        Coordinates, DirectionsRef,
        mesh::{
            Connectivities, Connectivity, Interfaces, Mesh, Tessellation, Watertight,
            retain::subset, tessellation::D,
        },
    },
    math::{Quantity, Scalar, Tensor, TensorVec},
    units::Length,
};
use alloc::collections::BTreeSet;
use core::array::from_fn;
use std::thread::{available_parallelism, scope};

const GRAZING_TOLERANCE: Scalar = 1.0e-4;
const TRIM_RATIO: Scalar = 0.1;

impl Watertight {
    /// Discards the cells of a background mesh lying outside this
    /// surface, leaving a mesh that covers the volume it encloses.
    ///
    /// A cell survives when the signed distances at its nodes satisfy
    /// `minimum + 0.1 * maximum >= 0`, so the cells straddling the surface
    /// are kept for [`buffer_hexes`](Mesh::buffer_hexes) to fit onto it.
    pub fn trim(&self, mesh: &mut Mesh<D>) -> Result<(), &'static str> {
        let signed = self.depths(mesh.coordinates());
        mesh.retain_elements(|_, element, _| {
            let (minimum, maximum) = element.iter().fold(
                (
                    Quantity::<Length>::new(Scalar::INFINITY),
                    Quantity::<Length>::new(Scalar::NEG_INFINITY),
                ),
                |(minimum, maximum), &node| (minimum.min(signed[node]), maximum.max(signed[node])),
            );
            minimum + maximum * TRIM_RATIO >= Quantity::default()
        });
        Ok(())
    }
}

impl Tessellation {
    /// How far inside the surface each point is, negative where it is outside.
    fn depths(&self, coordinates: &Coordinates<D>) -> Vec<Quantity<Length>> {
        let bvh = self.bvh();
        let surface = self.mesh();
        let surface_coordinates = surface.coordinates();
        let elements: Vec<&[usize]> = surface.connectivities().iter().flatten().collect();
        let normals: DirectionsRef<'_, D> = self.normals().iter().flatten().collect();
        let directions = NORMALIZED_DIRECTIONS;
        let number_of_nodes = coordinates.len();
        let mut signed = vec![Quantity::<Length>::new(Scalar::NEG_INFINITY); number_of_nodes];
        let threads = available_parallelism().map_or(1, |threads| threads.get());
        let chunk_size = number_of_nodes.div_ceil(threads).max(1);
        scope(|scope| {
            let (elements, normals, directions) = (&elements, &normals, &directions);
            signed
                .chunks_mut(chunk_size)
                .enumerate()
                .for_each(|(chunk, distances)| {
                    scope.spawn(move || {
                        let offset = chunk * chunk_size;
                        distances
                            .iter_mut()
                            .enumerate()
                            .for_each(|(local, distance)| {
                                let point = &coordinates[offset + local];
                                let inside = directions
                                    .iter()
                                    .find_map(|direction| {
                                        let ray = (point.clone(), direction.clone()).into();
                                        match bvh.intersect(&ray, surface_coordinates, elements) {
                                            None => Some(false),
                                            Some(hit) => {
                                                let normal = &normals[hit.index()];
                                                let cosine = (direction * normal) / normal.norm();
                                                (cosine.abs() > GRAZING_TOLERANCE)
                                                    .then_some(cosine > 0.0)
                                            }
                                        }
                                    })
                                    .unwrap_or(false);
                                if let Some((closest, _)) =
                                    bvh.closest_point(point, surface_coordinates, elements)
                                {
                                    let magnitude = (&closest - point).norm();
                                    *distance = if inside { magnitude } else { -magnitude };
                                }
                            });
                    });
                });
        });
        signed
    }
}

impl Interfaces {
    /// Discards the cells of a background mesh lying outside all the materials, as
    /// [`Watertight::trim`] does against the [`exterior`](Self::exterior), and gives each of
    /// those left its material, in a block labelled by it.
    ///
    /// A cell has the material its centroid is in, see [`owner`](Self::owner), or where that is in
    /// none, as for some of the cells straddling the outer surface, the material nearest it. The
    /// nodes and the order of the cells within each material are as they are after the trim.
    ///
    /// It fails where the mesh is not a single block of hexahedra or tetrahedra, or the materials
    /// have no exterior.
    pub fn trim(&self, mesh: &mut Mesh<D>) -> Result<(), &'static str> {
        if !matches!(
            mesh.connectivities(),
            [Connectivity::Hexahedral(_) | Connectivity::Tetrahedral(_)]
        ) {
            return Err("only a single block of hexahedra or tetrahedra can be trimmed");
        }
        self.exterior()?.trim(mesh)?;
        let owners = self.owners_of(mesh);
        let labels: Vec<usize> = owners
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let block = &mesh.connectivities()[0];
        let blocks: Vec<Connectivity> = labels
            .iter()
            .map(|&label| {
                let kept: Vec<&[usize]> = block
                    .iter()
                    .zip(&owners)
                    .filter(|&(_, &owner)| owner == label)
                    .map(|(element, _)| element)
                    .collect();
                subset(block, &kept, &mut |node| node)
            })
            .collect();
        *mesh = (
            Connectivities::from((blocks, labels)),
            mesh.coordinates().clone(),
        )
            .into();
        Ok(())
    }
    /// The material of each element of a mesh of one block.
    fn owners_of(&self, mesh: &Mesh<D>) -> Vec<usize> {
        let elements = mesh.connectivities()[0].iter();
        if self.solids() == 1 {
            return elements.map(|_| 0).collect();
        }
        let coordinates = mesh.coordinates();
        let mut centroids = Coordinates::new();
        elements.for_each(|element| {
            let centroid = from_fn(|axis| {
                element
                    .iter()
                    .map(|&node| coordinates[node][axis].value())
                    .sum::<Scalar>()
                    / element.len() as Scalar
            })
            .into();
            centroids.push(centroid)
        });
        let depths: Vec<Vec<Quantity<Length>>> = self
            .volumes()
            .iter()
            .map(|solid| solid.depths(&centroids))
            .collect();
        (0..centroids.len())
            .map(|element| {
                let depth = |solid: usize| depths[solid][element];
                (0..depths.len())
                    .rposition(|solid| depth(solid) >= Quantity::default())
                    .unwrap_or_else(|| {
                        (1..depths.len()).fold(0, |nearest, solid| {
                            if depth(solid) >= depth(nearest) {
                                solid
                            } else {
                                nearest
                            }
                        })
                    })
            })
            .collect()
    }
}
