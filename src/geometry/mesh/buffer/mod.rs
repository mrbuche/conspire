#[cfg(test)]
mod test;

mod restrict;
mod targeted;

use super::{Connectivity, Fitting, Mesh};
use crate::{
    geometry::oracle::ToSurfaceOracle,
    math::{FxHashMap, FxHashSet},
};
use core::array::from_fn;

const TET_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];

/// Splits the prism of a triangle `base` and the triangle `top` above it, node for node, into
/// three positively oriented tetrahedra, where `base` is wound as seen from the outside, from
/// above.
///
/// Each lateral quadrilateral is cut by the diagonal through the lowest numbered of its four
/// nodes. That depends on the quadrilateral's nodes alone, not on which of them are the base,
/// so the prisms either side of one cut it the same way, and since node numbers are a total
/// order the three diagonals can never wind around the prism, which is what would leave it
/// untetrahedralizable without a new node.
pub(crate) fn prism_tets(base: [usize; 3], top: [usize; 3]) -> [[usize; 4]; 3] {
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

/// Drops tetrahedra until the mesh boundary is edge-manifold: every boundary
/// edge carried by exactly two boundary faces.
///
/// [`trim`](Watertight::trim) keeps or discards a background cell by the
/// signed distances at its nodes alone, with no topological guard, so a
/// tetrahedral background can be left pinched along an edge or hanging by one.
/// Such a boundary cannot be given a layer, so each tetrahedron that
/// carries a boundary face on a non-manifold edge is removed, and the check
/// repeated, until the boundary closes up. A hexahedral background trimmed the
/// same way rarely pinches, and [`buffer_hexes`](Mesh::buffer_hexes) leaves it alone.
pub(in crate::geometry::mesh) fn manifold_boundary(mesh: &mut Mesh<3>) -> Result<(), &'static str> {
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
            return Ok(());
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
    /// The layer is of the one material, and only the outer surface is there to fit it to, so
    /// there is nothing to say where one block would meet another.
    fn one_hexahedral_block(&self) -> Result<(), &'static str> {
        matches!(self.connectivities(), [Connectivity::Hexahedral(_)])
            .then_some(())
            .ok_or("buffer_hexes requires a single hexahedral block")
    }
    /// Adds a buffer layer of hexahedra to a hexahedral mesh and fits it to
    /// the target.
    ///
    /// The mesh must be a single hexahedral block. It is first
    /// [restricted](Self::restrict), removing hexahedra until every boundary
    /// node has a direction in which it can move outward, and then each
    /// boundary quadrilateral raises one hexahedron.
    pub fn buffer_hexes<T: ToSurfaceOracle>(
        mut self,
        target: &T,
        fitting: Fitting,
    ) -> Result<Self, &'static str> {
        self.one_hexahedral_block()?;
        self.restrict()?;
        let count = self.number_of_nodes();
        let (mut mesh, nodes) = self.peel_boundary()?;
        let layer = &nodes[..mesh.number_of_nodes() - count];
        mesh.fit_to_oracles(&nodes, layer, &target.to_surface_oracle(), &[], fitting)?;
        Ok(mesh)
    }
    /// Adds a buffer layer of tetrahedra to a tetrahedral mesh and fits it to
    /// the target.
    ///
    /// The counterpart of [`buffer_hexes`](Self::buffer_hexes), differing in that each
    /// boundary triangle raises a prism split into three tetrahedra rather
    /// than one hexahedron, so the result stays a single tetrahedral block.
    ///
    /// It also runs no clearance pre-pass. The `restrict` pre-pass is
    /// defined on hexahedral boundary quadrilaterals and has no tetrahedral
    /// analogue yet, so a boundary leaving some node no feasible direction is
    /// fitted here rather than pruned first.
    pub fn buffer_tets<T: ToSurfaceOracle>(
        self,
        target: &T,
        fitting: Fitting,
    ) -> Result<Self, &'static str> {
        if !matches!(self.connectivities(), [Connectivity::Tetrahedral(_)]) {
            return Err("buffer_tets requires a single tetrahedral block");
        }
        let mut cleaned = self;
        manifold_boundary(&mut cleaned)?;
        let count = cleaned.number_of_nodes();
        let (mut mesh, nodes) = cleaned.peel_boundary()?;
        let layer = &nodes[..mesh.number_of_nodes() - count];
        mesh.fit_to_oracles(&nodes, layer, &target.to_surface_oracle(), &[], fitting)?;
        Ok(mesh)
    }
}
