#[cfg(test)]
mod test;

use crate::{
    domain::qmm::Basis,
    geometry::mesh::{Mesh, Simplex, SimplicialElements},
    math::{FxHashMap, Reference, Scalar, TensorRank1},
    units::ReciprocalLength,
};

type Entries<const D: usize> = Vec<(usize, GradientVector<D>)>;

const NOT_SIMPLICIAL: &str = "projected gradients require a triangular or tetrahedral mesh";

/// The gradient of a function with respect to position.
pub type GradientVector<const D: usize> = TensorRank1<D, Reference, ReciprocalLength>;

/// The gradient of each approximation function at each quadrature function.
#[derive(Clone, Debug)]
pub struct Gradients<const D: usize> {
    /// For each quadrature function, the approximation functions that are not zero on its
    /// support, in order, with the gradient of each there.
    pub values: Vec<Entries<D>>,
}

fn project<const D: usize, const N: usize>(
    mesh: &Mesh<D>,
    approximation: &Basis,
    quadrature: &Basis,
    simplices: &[Simplex<D, N>],
) -> Result<Vec<Entries<D>>, &'static str> {
    let approximation = approximation.by_node(mesh.number_of_nodes());
    let count = quadrature.values.len();
    let quadrature = quadrature.by_node(mesh.number_of_nodes());
    let mut sums = vec![FxHashMap::<usize, GradientVector<D>>::default(); count];
    let mut weights = vec![0.0; count];
    simplices.iter().for_each(|simplex| {
        let mut gradients = FxHashMap::<usize, GradientVector<D>>::default();
        simplex
            .nodes
            .iter()
            .zip(&simplex.gradients)
            .for_each(|(&node, shape_gradient)| {
                approximation[node].iter().for_each(|&(function, value)| {
                    *gradients.entry(function).or_default() += shape_gradient * value
                })
            });
        let mut measures = FxHashMap::<usize, Scalar>::default();
        simplex.nodes.iter().for_each(|&node| {
            quadrature[node].iter().for_each(|&(point, value)| {
                *measures.entry(point).or_default() += value * simplex.volume / N as Scalar
            })
        });
        measures.into_iter().for_each(|(point, measure)| {
            weights[point] += measure;
            gradients.iter().for_each(|(&function, gradient)| {
                *sums[point].entry(function).or_default() += gradient * measure
            })
        })
    });
    if weights.iter().any(|&weight| weight <= 0.0) {
        return Err("a quadrature function has no positive integral");
    }
    Ok(sums
        .into_iter()
        .zip(weights)
        .map(|(sum, weight)| {
            let mut entries: Entries<D> = sum
                .into_iter()
                .map(|(function, gradient)| (function, gradient / weight))
                .collect();
            entries.sort_unstable_by_key(|&(function, _)| function);
            entries
        })
        .collect())
}

impl<const D: usize> Mesh<D> {
    /// The lumped projected gradients of the approximation functions onto the quadrature
    /// functions.
    ///
    /// The gradient of each approximation function at a quadrature function is the average of
    /// its gradient over the mesh, weighted by the quadrature function. Reproducing linear
    /// fields, they give each quadrature function the exact gradient of a linear field, and
    /// integrate to the gradient of each approximation function.
    pub fn projected_gradients(
        &self,
        approximation: &Basis,
        quadrature: &Basis,
    ) -> Result<Gradients<D>, &'static str> {
        let values = match self.simplices().ok_or(NOT_SIMPLICIAL)?.elements() {
            SimplicialElements::Triangles(all) => project(self, approximation, quadrature, all)?,
            SimplicialElements::Tetrahedra(all) => project(self, approximation, quadrature, all)?,
        };
        Ok(Gradients { values })
    }
}
