//! A copy of the buffer as it was before the meshing of one material and of several were made one,
//! kept to check that meshes of one material come out the same to the last bit. Do not edit it.

#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate, Coordinates, Direction, Directions, DirectionsRef,
        mesh::{Connectivity, Fitting, Mesh, PrimitiveConnectivity, Tessellation, Verdict},
    },
    math::{CrossProduct, FxHashMap, FxHashSet, Quantity, Scalar, Tensor, TensorVec},
    units::Length,
};
use core::{array::from_fn, mem::replace};
use std::collections::hash_map::Entry;

const SWEEPS: usize = 50;
const SNAP_SWEEPS: usize = 6;

const TET_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];

struct DuplicatedBoundary {
    connectivities: Vec<Connectivity>,
    coordinates: Coordinates<3>,
    count: usize,
    duplicates: FxHashMap<usize, usize>,
    layer: Vec<usize>,
}

fn prism(face: &[usize], duplicates: &FxHashMap<usize, usize>) -> [[usize; 4]; 3] {
    let base: [usize; 3] = from_fn(|i| face[i]);
    prism_tets(base, base.map(|node| duplicates[&node]))
}

pub(super) fn prism_tets(base: [usize; 3], top: [usize; 3]) -> [[usize; 4]; 3] {
    let lowest = |nodes: [usize; 3]| (0..3).min_by_key(|&i| nodes[i]).expect("empty triangle");
    let first = lowest(base);
    if top[lowest(top)] < base[first] {
        return prism_tets(top, base).map(|[a, b, c, d]| [a, b, d, c]);
    }
    let [p0, p1, p2] = from_fn(|i| base[(first + i) % 3]);
    let [q0, q1, q2] = from_fn(|i| top[(first + i) % 3]);
    let opposite = [p1, p2, q1, q2]
        .into_iter()
        .min()
        .expect("empty quadrilateral");
    if opposite == p1 || opposite == q2 {
        [[p0, p1, p2, q2], [p0, p1, q2, q1], [p0, q1, q2, q0]]
    } else {
        [[p0, p1, p2, q1], [p0, p2, q2, q1], [p0, q2, q0, q1]]
    }
}

fn merge<const N: usize>(
    connectivities: &mut Vec<Connectivity>,
    cells: Vec<[usize; N]>,
    of_kind: fn(&Connectivity) -> bool,
    variant: fn(PrimitiveConnectivity<3, N>) -> Connectivity,
) -> Result<(), &'static str>
where
    PrimitiveConnectivity<3, N>: TryFrom<Connectivity, Error = &'static str>,
{
    match connectivities.iter().rposition(of_kind) {
        Some(index) => {
            let block = PrimitiveConnectivity::<3, N>::try_from(connectivities.remove(index))?;
            connectivities.insert(
                index,
                variant(block.into_iter().chain(cells).collect::<Vec<_>>().into()),
            )
        }
        None => connectivities.push(variant(cells.into())),
    }
    Ok(())
}

fn manifold_boundary(mut mesh: Mesh<3>) -> Result<Mesh<3>, &'static str> {
    for _ in 0..64 {
        let tets: Vec<[usize; 4]> = mesh
            .iter()
            .flatten()
            .map(|tet| from_fn(|i| tet[i]))
            .collect();
        let mut face_tets: FxHashMap<[usize; 3], Vec<usize>> = FxHashMap::default();
        for (element, tet) in tets.iter().enumerate() {
            for face in TET_FACES {
                let mut key = face.map(|node| tet[node]);
                key.sort_unstable();
                face_tets.entry(key).or_default().push(element);
            }
        }
        let mut edge_faces: FxHashMap<[usize; 2], u32> = FxHashMap::default();
        for (face, owners) in &face_tets {
            if owners.len() == 1 {
                for [a, b] in [[0, 1], [1, 2], [2, 0]] {
                    let mut edge = [face[a], face[b]];
                    edge.sort_unstable();
                    *edge_faces.entry(edge).or_insert(0) += 1;
                }
            }
        }
        let bad: FxHashSet<[usize; 2]> = edge_faces
            .into_iter()
            .filter_map(|(edge, count)| (count != 2).then_some(edge))
            .collect();
        if bad.is_empty() {
            return Ok(mesh);
        }
        let mut discard: FxHashSet<usize> = FxHashSet::default();
        for (face, owners) in &face_tets {
            if owners.len() == 1
                && [[0, 1], [1, 2], [2, 0]].iter().any(|&[a, b]| {
                    let mut edge = [face[a], face[b]];
                    edge.sort_unstable();
                    bad.contains(&edge)
                })
            {
                discard.insert(owners[0]);
            }
        }
        if discard.is_empty() {
            return Err("non-manifold boundary");
        }
        let mut element = 0;
        mesh.retain_elements(|_, _, _| {
            let keep = !discard.contains(&element);
            element += 1;
            keep
        });
    }
    Err("non-manifold boundary")
}

impl Mesh<3> {
    pub(super) fn frozen_buffer(
        mut self,
        target: &Tessellation,
        fitting: Fitting,
    ) -> Result<Self, &'static str> {
        self.frozen_restrict()?;
        let boundary = self.exterior_faces();
        let DuplicatedBoundary {
            mut connectivities,
            coordinates,
            count,
            duplicates,
            layer,
        } = self.frozen_duplicate_boundary(&boundary, 4, "non-quadrilateral boundary face")?;
        let cells = boundary
            .iter()
            .map(|face| {
                [
                    face[0],
                    face[1],
                    face[2],
                    face[3],
                    duplicates[&face[0]],
                    duplicates[&face[1]],
                    duplicates[&face[2]],
                    duplicates[&face[3]],
                ]
            })
            .collect::<Vec<_>>();
        merge(
            &mut connectivities,
            cells,
            |connectivity| matches!(connectivity, Connectivity::Hexahedral(_)),
            Connectivity::Hexahedral,
        )?;
        let mut mesh = Self::from((connectivities, coordinates));
        let nodes: Vec<usize> = layer.iter().copied().chain(0..count).collect();
        mesh.frozen_fit_to(&nodes, &layer, target, fitting)?;
        Ok(mesh)
    }
    pub(super) fn frozen_buffer_tets(
        self,
        target: &Tessellation,
        fitting: Fitting,
    ) -> Result<Self, &'static str> {
        let cleaned = manifold_boundary(self)?;
        let boundary = cleaned.exterior_faces();
        let DuplicatedBoundary {
            mut connectivities,
            coordinates,
            count,
            duplicates,
            layer,
        } = cleaned.frozen_duplicate_boundary(&boundary, 3, "non-triangular boundary face")?;
        let cells: Vec<[usize; 4]> = boundary
            .iter()
            .flat_map(|face| prism(face, &duplicates))
            .collect();
        merge(
            &mut connectivities,
            cells,
            |connectivity| matches!(connectivity, Connectivity::Tetrahedral(_)),
            Connectivity::Tetrahedral,
        )?;
        let mut mesh = Self::from((connectivities, coordinates));
        let nodes: Vec<usize> = layer.iter().copied().chain(0..count).collect();
        mesh.frozen_fit_to(&nodes, &layer, target, fitting)?;
        Ok(mesh)
    }
    fn frozen_duplicate_boundary(
        self,
        boundary: &[Vec<usize>],
        arity: usize,
        misshapen: &'static str,
    ) -> Result<DuplicatedBoundary, &'static str> {
        let mut edges = FxHashMap::default();
        boundary.iter().try_for_each(|face| {
            if face.len() != arity {
                return Err(misshapen);
            }
            (0..arity).for_each(|i| {
                let mut edge = [face[i], face[(i + 1) % arity]];
                edge.sort_unstable();
                *edges.entry(edge).or_insert(0u8) += 1;
            });
            Ok(())
        })?;
        if edges.values().any(|&count| count != 2) {
            return Err("non-manifold boundary");
        }
        let (connectivities, mut coordinates) = self.into();
        let connectivities = connectivities.into_blocks();
        let count = coordinates.len();
        let mut duplicates = FxHashMap::default();
        let mut layer = Vec::new();
        boundary.iter().flatten().for_each(|&node| {
            if let Entry::Vacant(slot) = duplicates.entry(node) {
                slot.insert(coordinates.len());
                layer.push(coordinates.len());
                let point = coordinates[node].clone();
                coordinates.push(point);
            }
        });
        Ok(DuplicatedBoundary {
            connectivities,
            coordinates,
            count,
            duplicates,
            layer,
        })
    }
}

const RINGS: usize = 2;

fn worst(mesh: &Mesh<3>) -> Scalar {
    mesh.minimum_scaled_jacobians()
        .iter()
        .flatten()
        .fold(Scalar::INFINITY, |worst, &quality| worst.min(quality))
}

impl Mesh<3> {
    pub(super) fn frozen_buffer_targeted(
        mut self,
        target: &Tessellation,
        fitting: Fitting,
        threshold: Scalar,
    ) -> Result<Self, &'static str> {
        self.frozen_restrict()?;
        let boundary = self.exterior_faces();
        let DuplicatedBoundary {
            mut connectivities,
            coordinates,
            count,
            duplicates,
            layer,
        } = self.frozen_duplicate_boundary(&boundary, 4, "non-quadrilateral boundary face")?;
        let sizes: Vec<Quantity<Length>> = boundary
            .iter()
            .map(|face| face_size(face, &coordinates))
            .collect();
        let index = target.features().index(
            sizes
                .iter()
                .copied()
                .fold(Quantity::new(0.0), Quantity::max),
        );
        let shell: Vec<[usize; 8]> = boundary
            .iter()
            .map(|face| {
                let n: [usize; 4] = from_fn(|i| face[i]);
                let m: [usize; 4] = n.map(|node| duplicates[&node]);
                [n[0], n[1], n[2], n[3], m[0], m[1], m[2], m[3]]
            })
            .collect();
        merge(
            &mut connectivities,
            shell.clone(),
            |connectivity| matches!(connectivity, Connectivity::Hexahedral(_)),
            Connectivity::Hexahedral,
        )?;
        let mut mesh = Self::from((connectivities, coordinates));
        let nodes: Vec<usize> = layer.iter().copied().chain(0..count).collect();
        mesh.frozen_fit_to(&nodes, &layer, target, fitting)?;
        if !mesh
            .connectivities()
            .iter()
            .all(|connectivity| matches!(connectivity, Connectivity::Hexahedral(_)))
        {
            return Ok(mesh);
        }
        let qualities = &mesh.minimum_scaled_jacobians()[mesh.connectivities().len() - 1];
        let first = qualities.len() - shell.len();
        let old: Vec<Scalar> = qualities[first..].to_vec();
        let bad: Vec<bool> = shell
            .iter()
            .enumerate()
            .map(|(face, cell)| {
                let centroid = cell[4..]
                    .iter()
                    .map(|&node| &mesh.coordinates()[node])
                    .sum::<Coordinate<3>>()
                    / 4.0;
                old[face] < threshold
                    && (index.nearest_corner(&centroid, sizes[face]).is_some()
                        || index.nearest_crease(&centroid, sizes[face]).is_some())
            })
            .collect();
        if !bad.iter().any(|&flag| flag) {
            return Ok(mesh);
        }
        let baseline = worst(&mesh);
        let (fitted, fitted_coordinates) = mesh.into();
        let blocks: Vec<Vec<[usize; 8]>> = fitted
            .into_blocks()
            .into_iter()
            .map(|connectivity| {
                PrimitiveConnectivity::<3, 8>::try_from(connectivity)
                    .map(|block| block.into_iter().collect())
            })
            .collect::<Result<_, _>>()?;
        let hexahedra = |blocks: Vec<Vec<[usize; 8]>>| -> Vec<Connectivity> {
            blocks
                .into_iter()
                .map(|block| Connectivity::Hexahedral(block.into()))
                .collect()
        };
        let assemble = |flags: &[bool]| -> Result<Self, &'static str> {
            let mut coordinates = fitted_coordinates.clone();
            let fitted_count = coordinates.len();
            let mut layer = layer.clone();
            let mut blocks = blocks.clone();
            let mut pyramids: Vec<[usize; 5]> = Vec::new();
            let last = blocks.last_mut().ok_or("no hexahedral block")?;
            last.truncate(first);
            shell.iter().zip(flags).for_each(|(cell, &flag)| {
                if flag {
                    let apex = coordinates.len();
                    let centroid = cell[4..]
                        .iter()
                        .map(|&node| &coordinates[node])
                        .sum::<Coordinate<3>>()
                        / 4.0;
                    coordinates.push(centroid);
                    layer.push(apex);
                    let (n, m) = (&cell[..4], &cell[4..]);
                    pyramids.push([n[0], n[1], n[2], n[3], apex]);
                    (0..4).for_each(|i| {
                        let j = (i + 1) % 4;
                        pyramids.push([n[j], n[i], m[i], m[j], apex]);
                    });
                } else {
                    last.push(*cell);
                }
            });
            let mut connectivities = hexahedra(blocks);
            connectivities.push(Connectivity::Pyramidal(pyramids.into()));
            let mut mesh = Self::from((connectivities, coordinates));
            let neighbors = mesh.node_node_connectivity().to_vec();
            let mut free = vec![false; mesh.number_of_nodes()];
            let mut front: Vec<usize> = (fitted_count..free.len())
                .chain(
                    shell
                        .iter()
                        .zip(flags)
                        .filter(|&(_, &flag)| flag)
                        .flat_map(|(cell, _)| cell.iter().copied()),
                )
                .collect();
            front.iter().for_each(|&node| free[node] = true);
            for _ in 0..RINGS {
                front = front
                    .into_iter()
                    .flat_map(|node| neighbors[node].iter().copied())
                    .filter(|&node| !replace(&mut free[node], true))
                    .collect();
            }
            let free: Vec<usize> = (0..free.len()).filter(|&node| free[node]).collect();
            let layer: Vec<usize> = layer
                .into_iter()
                .filter(|node| free.binary_search(node).is_ok())
                .collect();
            mesh.frozen_fit_to(&free, &layer, target, fitting)?;
            Ok(mesh)
        };
        let unchanged = || Self::from((hexahedra(blocks.clone()), fitted_coordinates.clone()));
        let trial = assemble(&bad)?;
        let fans = trial
            .minimum_scaled_jacobians()
            .pop()
            .ok_or("no pyramidal block")?;
        let mut fan = 0;
        let accepted: Vec<bool> = bad
            .iter()
            .enumerate()
            .map(|(face, &flag)| {
                flag && {
                    let quality = fans[5 * fan..5 * fan + 5]
                        .iter()
                        .fold(Scalar::INFINITY, |worst, &quality| worst.min(quality));
                    fan += 1;
                    quality >= old[face]
                }
            })
            .collect();
        let candidate = if accepted == bad {
            trial
        } else if accepted.iter().any(|&flag| flag) {
            assemble(&accepted)?
        } else {
            return Ok(unchanged());
        };
        Ok(if worst(&candidate) >= baseline {
            candidate
        } else {
            unchanged()
        })
    }
}

fn face_size(face: &[usize], coordinates: &Coordinates<3>) -> Quantity<Length> {
    (0..4)
        .map(|i| (&coordinates[face[(i + 1) % 4]] - &coordinates[face[i]]).norm())
        .sum::<Quantity<Length>>()
        / 4.0
}

const ASCENT_ITERATIONS: usize = 64;
const PASSES: usize = 64;
const TOLERANCE: Scalar = 1.0e-6;

impl Mesh<3> {
    pub(super) fn frozen_restrict(&mut self) -> Result<(), &'static str> {
        for _ in 0..PASSES {
            let [Connectivity::Hexahedral(block)] = self.connectivities() else {
                return Err("restrict requires a single hexahedral block");
            };
            let local_faces = self.connectivities()[0].local_faces();
            let hexes: Vec<[usize; 8]> = block.iter().copied().collect();
            let coordinates = self.coordinates();
            let mut faces = FxHashMap::<[usize; 4], Vec<(usize, [usize; 4])>>::default();
            hexes.iter().enumerate().for_each(|(hex_index, hex)| {
                local_faces.iter().for_each(|local| {
                    let oriented: [usize; 4] = from_fn(|i| hex[local[i]]);
                    let mut key = oriented;
                    key.sort_unstable();
                    faces.entry(key).or_default().push((hex_index, oriented));
                })
            });
            let boundary: Vec<(usize, [usize; 4])> = faces
                .into_values()
                .filter_map(|mut group| (group.len() == 1).then(|| group.pop().unwrap()))
                .collect();
            let normals: Directions<3> = boundary
                .iter()
                .map(|(_, face)| {
                    let diagonal_0 = &coordinates[face[2]] - &coordinates[face[0]];
                    let diagonal_1 = &coordinates[face[3]] - &coordinates[face[1]];
                    diagonal_0.cross(diagonal_1).normalized()
                })
                .collect();
            let mut vertex_faces = FxHashMap::<usize, Vec<usize>>::default();
            boundary.iter().enumerate().for_each(|(index, (_, face))| {
                face.iter()
                    .for_each(|&node| vertex_faces.entry(node).or_default().push(index));
            });
            let mut face_counts = FxHashMap::default();
            boundary.iter().for_each(|&(hex_index, _)| {
                face_counts
                    .entry(hex_index)
                    .and_modify(|count| *count += 1)
                    .or_insert(1);
            });
            let mut offenders = FxHashSet::default();
            vertex_faces.values().for_each(|indices| {
                if indices.len() > 1 {
                    let locals = indices.iter().map(|&i| &normals[i]).collect();
                    if !feasible(&locals) {
                        let worst = indices
                            .iter()
                            .copied()
                            .max_by_key(|&i| face_counts[&boundary[i].0])
                            .unwrap();
                        offenders.insert(boundary[worst].0);
                    }
                }
            });
            if offenders.is_empty() {
                return Ok(());
            }
            self.retain_elements(|index, _, _| !offenders.contains(&index));
        }
        Err("clearance restriction did not converge")
    }
}

fn feasible(normals: &DirectionsRef<3>) -> bool {
    let mut e: Direction<3> = normals.iter().copied().sum();
    if e.norm() < TOLERANCE {
        e = normals[0].clone();
    }
    e = e.normalized();
    let mut best = Scalar::NEG_INFINITY;
    for _ in 0..ASCENT_ITERATIONS {
        let (worst_index, worst) = normals
            .iter()
            .enumerate()
            .map(|(i, &n)| (i, (n * &e).value()))
            .fold((0, Scalar::INFINITY), |(bi, bv), (i, v)| {
                if v < bv { (i, v) } else { (bi, bv) }
            });
        best = best.max(worst);
        let candidate = &e + &normals[worst_index];
        if candidate.norm() < TOLERANCE {
            break;
        }
        e = candidate.normalized();
    }
    best > TOLERANCE
}

impl Mesh<3> {
    pub(super) fn frozen_fit_to(
        &mut self,
        free: &[usize],
        boundary: &[usize],
        target: &Tessellation,
        fitting: Fitting,
    ) -> Result<(), &'static str> {
        let sweeps = match fitting {
            Fitting::Soft => SWEEPS,
            Fitting::Snap => SNAP_SWEEPS,
        };
        self.fit_patches(free, &[(target, self.exterior_faces())], sweeps)?;
        if let Fitting::Snap = fitting {
            self.project(target, boundary)?;
            let pinned: FxHashSet<usize> = boundary.iter().copied().collect();
            let interior: Vec<usize> = free
                .iter()
                .copied()
                .filter(|node| !pinned.contains(node))
                .collect();
            self.fit_patches(&interior, &[(target, self.exterior_faces())], SWEEPS)?;
        }
        Ok(())
    }
}
