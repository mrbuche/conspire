#[cfg(test)]
mod test;

use crate::{
    domain::qmm::Basis,
    geometry::mesh::{Mesh, Simplex, SimplicialElements},
    math::{FxHashMap, Quantity, Scalar},
    units::{Area, Volume},
};

const NOT_SIMPLICIAL: &str = "inner products require a triangular or tetrahedral mesh";

/// For each function, the index of each function that shares support with it, in ascending
/// order, and the integral of their product.
pub type InnerProducts<U> = Vec<Vec<(usize, Quantity<U>)>>;

fn products<const D: usize, const N: usize, U>(
    mesh: &Mesh<D>,
    basis: &Basis,
    simplices: &[Simplex<D, N>],
) -> InnerProducts<U> {
    let by_node = basis.by_node(mesh.number_of_nodes());
    let mut rows = vec![FxHashMap::<usize, Scalar>::default(); basis.values.len()];
    simplices.iter().for_each(|simplex| {
        let mut local = FxHashMap::<usize, [Scalar; N]>::default();
        simplex.nodes.iter().enumerate().for_each(|(a, &node)| {
            by_node[node]
                .iter()
                .for_each(|&(function, value)| local.entry(function).or_insert([0.0; N])[a] = value)
        });
        let scale = simplex.volume / (N * (N + 1)) as Scalar;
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
    Ok(match mesh.simplices().ok_or(NOT_SIMPLICIAL)?.elements() {
        SimplicialElements::Triangles(all) => products(mesh, basis, all),
        SimplicialElements::Tetrahedra(all) => products(mesh, basis, all),
    })
}

impl Mesh<2> {
    /// The integral over the mesh of the product of each pair of functions with overlapping
    /// support, each taken as linear over every element.
    pub fn inner_products(&self, basis: &Basis) -> Result<InnerProducts<Area>, &'static str> {
        inner_products(self, basis)
    }
}

impl Mesh<3> {
    /// The integral over the mesh of the product of each pair of functions with overlapping
    /// support, each taken as linear over every element.
    pub fn inner_products(&self, basis: &Basis) -> Result<InnerProducts<Volume>, &'static str> {
        inner_products(self, basis)
    }
}
