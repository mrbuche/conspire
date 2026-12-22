#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh},
    },
    math::{Reference, Scalar, Tensor, TensorRank1},
    units::ReciprocalLength,
};
use core::array::from_fn;

/// The gradient of a linear shape function of a simplex.
pub(crate) type ShapeGradient<const D: usize> = TensorRank1<D, Reference, ReciprocalLength>;

/// A simplex with N nodes embedded in D dimensions, with the constant
/// gradients of its linear shape functions.
#[derive(Clone)]
pub(crate) struct Simplex<const D: usize, const N: usize> {
    /// The nodes of the mesh at the corners, in the order of the element.
    pub(crate) nodes: [usize; N],
    /// The length, area or volume, in meters to the power of N - 1.
    pub(crate) volume: Scalar,
    /// The gradient of the shape function of each node, in the same order.
    pub(crate) gradients: [ShapeGradient<D>; N],
}

impl<const D: usize, const N: usize> Simplex<D, N> {
    pub(crate) fn new(nodes: [usize; N], points: [Coordinate<D>; N]) -> Self {
        let edges: [Coordinate<D>; N] = from_fn(|i| &points[i] - &points[0]);
        let mut orthogonal = edges.clone();
        let mut volume = 1.0;
        (1..N).for_each(|i| {
            (1..i).for_each(|j| {
                let along = (&orthogonal[i] * &orthogonal[j]).ratio(orthogonal[j].norm_squared());
                let projection = &orthogonal[j] * along;
                orthogonal[i] -= projection;
            });
            volume *= orthogonal[i].norm().value() / i as Scalar;
        });
        let mut gradients: [ShapeGradient<D>; N] = from_fn(|_| ShapeGradient::default());
        (1..N).rev().for_each(|i| {
            let squared = orthogonal[i].norm_squared();
            let mut gradient = &orthogonal[i] / squared;
            (i + 1..N).for_each(|j| {
                gradient -= &gradients[j] * (&edges[j] * &orthogonal[i]).ratio(squared)
            });
            gradients[i] = gradient;
        });
        gradients[0] = -gradients.iter().sum::<ShapeGradient<D>>();
        Self {
            nodes,
            volume,
            gradients,
        }
    }
}

impl<const D: usize> Mesh<D> {
    /// The given elements as simplices with N nodes, or nothing unless every
    /// block of the mesh is triangles (N = 3) or tetrahedra (N = 4).
    pub(crate) fn simplices_over<const N: usize>(
        &self,
        elements: &[usize],
    ) -> Option<Vec<Simplex<D, N>>> {
        if !self.iter().all(|block| {
            matches!(
                block,
                Connectivity::Triangular(_) | Connectivity::Tetrahedral(_)
            ) && block.number_of_nodes_per_element() == Some(N)
        }) {
            return None;
        }
        let all: Vec<&[usize]> = self.iter().flat_map(|block| block.iter()).collect();
        let coordinates = self.coordinates();
        Some(
            elements
                .iter()
                .map(|&element| {
                    let nodes: [usize; N] = from_fn(|c| all[element][c]);
                    Simplex::new(nodes, nodes.map(|node| coordinates[node].clone()))
                })
                .collect(),
        )
    }
}
