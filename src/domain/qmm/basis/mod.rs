#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh, Patch},
    },
    math::{
        FxHashMap, FxHashSet, Quantity, Scalar, Vector,
        interpolate::{moving_least_squares, quartic_weight},
        parallel::parallel_map_init,
    },
    units::Length,
};

const NOT_SIMPLICIAL: &str = "reproducing bases require a triangular or tetrahedral mesh";

/// Reproducing basis functions on the nodes of a mesh, one for each seed.
///
/// For each seed, the nodes at which its basis function is not zero, with the
/// value there. The function is defined between nodes by linear interpolation
/// over the elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Basis {
    /// The node that each function is centered on.
    pub seeds: Vec<usize>,
    /// The nodes at which the function of each seed is not zero, in order, with its value there.
    pub values: Vec<Vec<(usize, Scalar)>>,
}

fn sorted(mut face: Vec<usize>) -> Vec<usize> {
    face.sort_unstable();
    face
}

/// The faces of every element, numbered once so that a patch can count how many
/// of its elements touch each face without hashing the faces again.
struct Faces {
    /// Where the faces of each element start among the members, and where the last ones end.
    pointers: Vec<usize>,
    /// The numbers of the faces of each element, one element after another.
    members: Vec<usize>,
    /// The nodes of each face, in order.
    nodes: Vec<Vec<usize>>,
    /// Whether each face is on the boundary of the mesh.
    exterior: Vec<bool>,
}

impl Faces {
    fn new(elements: &[(&Connectivity, &[usize])], exterior: &FxHashSet<Vec<usize>>) -> Self {
        let mut numbers = FxHashMap::<Vec<usize>, usize>::default();
        let mut nodes = Vec::new();
        let mut exterior_faces = Vec::new();
        let mut pointers = vec![0];
        let mut members = Vec::new();
        elements.iter().for_each(|&(block, element)| {
            members.extend(block.element_faces(element).into_iter().map(|face| {
                *numbers.entry(sorted(face)).or_insert_with_key(|face| {
                    nodes.push(face.clone());
                    exterior_faces.push(exterior.contains(face));
                    nodes.len() - 1
                })
            }));
            pointers.push(members.len());
        });
        Self {
            pointers,
            members,
            nodes,
            exterior: exterior_faces,
        }
    }
    fn of(&self, element: usize) -> &[usize] {
        &self.members[self.pointers[element]..self.pointers[element + 1]]
    }
}

/// The radius to which a weight function reaches, which is the distance to the
/// nearest patch boundary that cuts through the mesh, if that is within the radius.
///
/// The parts of the patch boundary that are the mesh boundary are excluded, so
/// weight functions do not shrink away from where the domain simply ends.
fn interior_radius(
    faces: &Faces,
    counts: &mut [u8],
    patch: &Patch,
    distances: &[(usize, Quantity<Length>)],
    radius: Quantity<Length>,
) -> Quantity<Length> {
    let of_patch = || patch.elements.iter().flat_map(|&element| faces.of(element));
    of_patch().for_each(|&face| counts[face] += 1);
    let cut = of_patch()
        .filter(|&&face| counts[face] == 1 && !faces.exterior[face])
        .flat_map(|&face| &faces.nodes[face])
        .map(|node| {
            let at = distances
                .binary_search_by_key(node, |&(n, _)| n)
                .expect("patch node has a distance");
            distances[at].1
        })
        .fold(radius, Quantity::min);
    of_patch().for_each(|&face| counts[face] = 0);
    cut
}

impl Basis {
    /// For each node of a mesh with this many, the functions that are not zero there, in order,
    /// with their values.
    pub(super) fn by_node(&self, number_of_nodes: usize) -> Vec<Vec<(usize, Scalar)>> {
        let mut by_node = vec![Vec::new(); number_of_nodes];
        self.values
            .iter()
            .enumerate()
            .for_each(|(function, values)| {
                values
                    .iter()
                    .for_each(|&(node, value)| by_node[node].push((function, value)))
            });
        by_node
    }
}

impl<const D: usize> Mesh<D> {
    /// The reproducing basis of moving least squares on the nodes of the mesh,
    /// with a function for each seed node.[^1]
    ///
    /// Each function is supported on the [patch](Mesh::patch) of its seed for the
    /// radius. Its weight is a [quartic](quartic_weight) of the geodesic distance
    /// from the seed, reaching zero at the nearest place the patch is cut off from
    /// the rest of the mesh, and the functions
    /// [reproduce](moving_least_squares) polynomials up to the degree.
    ///
    /// [^1]: J. E. Bishop, [Comput. Methods Appl. Mech. Eng. **420**, 116725 (2024)](https://doi.org/10.1016/j.cma.2023.116725).
    pub fn reproducing_basis(
        &self,
        seeds: &[usize],
        radius: Quantity<Length>,
        degree: usize,
        threads: usize,
    ) -> Result<Basis, &'static str> {
        let simplices = self.simplices().ok_or(NOT_SIMPLICIAL)?;
        let patcher = self.patcher(radius);
        let exterior: FxHashSet<Vec<usize>> =
            self.exterior_faces().into_iter().map(sorted).collect();
        let elements: Vec<(&Connectivity, &[usize])> = self
            .iter()
            .flat_map(|block| block.iter().map(move |element| (block, element)))
            .collect();
        let faces = Faces::new(&elements, &exterior);
        let coordinates = self.coordinates();
        let weights = parallel_map_init(
            seeds,
            threads,
            || (patcher.scratch(), vec![0_u8; faces.nodes.len()]),
            |(scratch, counts), &seed| -> Result<Vec<(usize, Scalar)>, &'static str> {
                let patch = patcher.patch(scratch, seed);
                let distances = simplices.geodesic_distances_among(seed, &patch.elements)?;
                let cut = interior_radius(&faces, counts, &patch, &distances, radius);
                if cut <= Quantity::new(0.0) {
                    return Err("seed is on the interior boundary of its own patch");
                }
                Ok(distances
                    .into_iter()
                    .map(|(node, distance)| (node, quartic_weight(distance, cut)))
                    .filter(|&(_, weight)| weight > 0.0)
                    .collect())
            },
        );
        let mut nodes_seeds = vec![Vec::new(); self.number_of_nodes()];
        weights
            .into_iter()
            .enumerate()
            .try_for_each(|(index, entries)| {
                entries?
                    .into_iter()
                    .for_each(|(node, weight)| nodes_seeds[node].push((index, weight)));
                Ok::<_, &'static str>(())
            })?;
        let covered = self
            .node_element_connectivity()
            .iter()
            .zip(&nodes_seeds)
            .all(|(elements, entries)| elements.is_empty() || !entries.is_empty());
        if !covered {
            return Err("seeds do not cover the mesh");
        }
        let mut values = vec![Vec::new(); seeds.len()];
        nodes_seeds
            .iter()
            .enumerate()
            .filter(|(_, entries)| !entries.is_empty())
            .try_for_each(|(node, entries)| {
                let centers: Vec<Coordinate<D>> = entries
                    .iter()
                    .map(|&(index, _)| coordinates[seeds[index]].clone())
                    .collect();
                let weights: Vector = entries.iter().map(|&(_, weight)| weight).collect();
                let functions =
                    moving_least_squares(&coordinates[node], &centers, &weights, degree).map_err(
                        |_| "too few seeds reach a node; enlarge the radius or add seeds",
                    )?;
                entries
                    .iter()
                    .zip(functions)
                    .for_each(|(&(index, _), value)| values[index].push((node, value)));
                Ok::<_, &'static str>(())
            })?;
        Ok(Basis {
            seeds: seeds.to_vec(),
            values,
        })
    }
}
