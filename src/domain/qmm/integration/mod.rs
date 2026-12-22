#[cfg(test)]
mod test;

use crate::{
    domain::qmm::Basis,
    geometry::mesh::{Mesh, Simplex, SimplicialElements},
    math::{CrossProduct, Quantity, Scalar, Tensor},
    units::{Area, Volume},
};

const NOT_SIMPLICIAL: &str = "integrals require a triangular or tetrahedral mesh";
const NOT_TRIANGULAR: &str = "surface integrals require triangular faces";

/// The share of the mesh assigned to each node, which is an equal part of the area or volume of
/// each element the node belongs to.
fn node_shares<const D: usize, const N: usize>(
    simplices: &[Simplex<D, N>],
    number_of_nodes: usize,
) -> Vec<Scalar> {
    let mut shares = vec![0.0; number_of_nodes];
    simplices.iter().for_each(|simplex| {
        simplex
            .nodes
            .iter()
            .for_each(|&node| shares[node] += simplex.volume / N as Scalar)
    });
    shares
}

/// The share of the area of the faces that is assigned to each node.
fn area_shares(mesh: &Mesh<3>, faces: &[Vec<usize>]) -> Result<Vec<Quantity<Area>>, &'static str> {
    let coordinates = mesh.coordinates();
    let mut shares = vec![Quantity::default(); mesh.number_of_nodes()];
    faces.iter().try_for_each(|face| {
        let [a, b, c]: [usize; 3] = face.as_slice().try_into().map_err(|_| NOT_TRIANGULAR)?;
        let area = (&coordinates[b] - &coordinates[a])
            .cross(&coordinates[c] - &coordinates[a])
            .norm()
            * 0.5;
        [a, b, c]
            .into_iter()
            .for_each(|node| shares[node] += area / 3.0);
        Ok::<_, &'static str>(())
    })?;
    Ok(shares)
}

fn integrals<const D: usize, U>(
    mesh: &Mesh<D>,
    basis: &Basis,
) -> Result<Vec<Quantity<U>>, &'static str> {
    let shares = match mesh.simplices().ok_or(NOT_SIMPLICIAL)?.elements() {
        SimplicialElements::Triangles(all) => node_shares(all, mesh.number_of_nodes()),
        SimplicialElements::Tetrahedra(all) => node_shares(all, mesh.number_of_nodes()),
    };
    Ok(basis
        .values
        .iter()
        .map(|values| {
            Quantity::new(
                values
                    .iter()
                    .map(|&(node, value)| value * shares[node])
                    .sum(),
            )
        })
        .collect())
}

impl Mesh<2> {
    /// The integral over the mesh of each basis function, linear over every element.
    pub fn integrals(&self, basis: &Basis) -> Result<Vec<Quantity<Area>>, &'static str> {
        integrals(self, basis)
    }
}

impl Mesh<3> {
    /// The integral over the mesh of each basis function, linear over every element.
    pub fn integrals(&self, basis: &Basis) -> Result<Vec<Quantity<Volume>>, &'static str> {
        integrals(self, basis)
    }
    /// The integral of each basis function over triangular faces of the mesh, which is exact.
    pub fn face_integrals(
        &self,
        basis: &Basis,
        faces: &[Vec<usize>],
    ) -> Result<Vec<Quantity<Area>>, &'static str> {
        let shares = area_shares(self, faces)?;
        Ok(basis
            .values
            .iter()
            .map(|values| {
                values
                    .iter()
                    .map(|&(node, value)| shares[node] * value)
                    .sum()
            })
            .collect())
    }
}
