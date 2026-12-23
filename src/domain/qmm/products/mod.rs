#[cfg(test)]
mod test;

use crate::{
    domain::qmm::{
        Basis,
        integration::{edge_faces, triangle_faces},
    },
    geometry::mesh::{Mesh, Simplex, SimplicialElements},
    math::{FxHashMap, Quantity, Scalar},
    units::{Area, Length, Volume},
};

const NOT_SIMPLICIAL: &str = "inner products require a triangular or tetrahedral mesh";

/// For each function, the index of each function that shares support with it, in ascending
/// order, and the integral of their product.
pub type InnerProducts<U> = Vec<Vec<(usize, Quantity<U>)>>;

/// The inner products over simplices, each given by its nodes and its measure.
fn products<const N: usize, U>(
    basis: &Basis,
    number_of_nodes: usize,
    simplices: impl Iterator<Item = ([usize; N], Scalar)>,
) -> InnerProducts<U> {
    let by_node = basis.by_node(number_of_nodes);
    let mut rows = vec![FxHashMap::<usize, Scalar>::default(); basis.values.len()];
    simplices.for_each(|(nodes, measure)| {
        let mut local = FxHashMap::<usize, [Scalar; N]>::default();
        nodes.iter().enumerate().for_each(|(a, &node)| {
            by_node[node]
                .iter()
                .for_each(|&(function, value)| local.entry(function).or_insert([0.0; N])[a] = value)
        });
        let scale = measure / (N * (N + 1)) as Scalar;
        let sums = local
            .into_iter()
            .map(|(function, values)| (function, values.iter().sum::<Scalar>(), values))
            .collect::<Vec<_>>();
        sums.iter().for_each(|&(i, sum_i, values_i)| {
            sums.iter().for_each(|&(j, sum_j, values_j)| {
                let diagonal: Scalar = values_i.iter().zip(&values_j).map(|(a, b)| a * b).sum();
                *rows[i].entry(j).or_default() += scale * (sum_i * sum_j + diagonal);
            })
        })
    });
    rows.into_iter()
        .map(|row| {
            let mut row = row
                .into_iter()
                .map(|(function, product)| (function, Quantity::new(product)))
                .collect::<Vec<_>>();
            row.sort_unstable_by_key(|&(function, _)| function);
            row
        })
        .collect()
}

fn inner_products<const D: usize, U>(
    mesh: &Mesh<D>,
    basis: &Basis,
) -> Result<InnerProducts<U>, &'static str> {
    let number_of_nodes = mesh.number_of_nodes();
    Ok(match mesh.simplices().ok_or(NOT_SIMPLICIAL)?.elements() {
        SimplicialElements::Triangles(all) => {
            products(basis, number_of_nodes, measured(all.iter()))
        }
        SimplicialElements::Tetrahedra(all) => {
            products(basis, number_of_nodes, measured(all.iter()))
        }
    })
}

/// The nodes and measure of each simplex.
fn measured<'a, const D: usize, const N: usize>(
    simplices: impl Iterator<Item = &'a Simplex<D, N>>,
) -> impl Iterator<Item = ([usize; N], Scalar)> {
    simplices.map(|simplex| (simplex.nodes, simplex.volume))
}

impl Mesh<2> {
    /// The integral over the mesh of the product of each pair of functions with overlapping
    /// support, each taken as linear over every element.
    pub fn inner_products(&self, basis: &Basis) -> Result<InnerProducts<Area>, &'static str> {
        inner_products(self, basis)
    }
    /// The integral over faces of the mesh, which are edges, of the product of each pair of
    /// functions with overlapping support, which is exact.
    pub fn face_inner_products(
        &self,
        basis: &Basis,
        faces: &[Vec<usize>],
    ) -> Result<InnerProducts<Length>, &'static str> {
        let edges = edge_faces(self, faces)?;
        Ok(products(
            basis,
            self.number_of_nodes(),
            edges
                .into_iter()
                .map(|(nodes, length)| (nodes, length.value())),
        ))
    }
}

impl Mesh<3> {
    /// The integral over the mesh of the product of each pair of functions with overlapping
    /// support, each taken as linear over every element.
    pub fn inner_products(&self, basis: &Basis) -> Result<InnerProducts<Volume>, &'static str> {
        inner_products(self, basis)
    }
    /// The integral over triangular faces of the mesh of the product of each pair of functions
    /// with overlapping support, which is exact.
    pub fn face_inner_products(
        &self,
        basis: &Basis,
        faces: &[Vec<usize>],
    ) -> Result<InnerProducts<Area>, &'static str> {
        let triangles = triangle_faces(self, faces)?;
        Ok(products(
            basis,
            self.number_of_nodes(),
            triangles
                .into_iter()
                .map(|(nodes, area)| (nodes, area.value())),
        ))
    }
}
