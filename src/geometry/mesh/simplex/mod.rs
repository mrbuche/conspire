#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::{Connectivity, Mesh},
    },
    math::{Reference, Scalar, Tensor, TensorRank1},
    units::ReciprocalLength,
};
use core::array::from_fn;

/// The gradient of a linear shape function of a simplex.
pub type ShapeGradient<const D: usize> = TensorRank1<D, Reference, ReciprocalLength>;

/// A simplex with N nodes embedded in D dimensions, with the constant
/// gradients of its linear shape functions.
#[derive(Clone)]
pub struct Simplex<const D: usize, const N: usize> {
    /// The nodes of the mesh at the corners, in the order of the element.
    pub nodes: [usize; N],
    /// The length, area or volume, in meters to the power of N - 1.
    pub volume: Scalar,
    /// The gradient of the shape function of each node, in the same order.
    pub gradients: [ShapeGradient<D>; N],
}

impl<const D: usize, const N: usize> Simplex<D, N> {
    /// The simplex with the given nodes of a mesh at the given points. The volume is zero, and the
    /// gradients are not finite, if the points do not span a simplex.
    pub fn new(nodes: [usize; N], points: [Coordinate<D>; N]) -> Self {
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

/// The simplices of a mesh, which are either all triangles or all tetrahedra.
pub enum SimplicialElements<const D: usize> {
    /// Every element is a triangle.
    Triangles(Vec<Simplex<D, 3>>),
    /// Every element is a tetrahedron.
    Tetrahedra(Vec<Simplex<D, 4>>),
}

/// Elements of a mesh of triangles or tetrahedra as a simplex, built once to be used many times.
pub struct Simplices<'a, const D: usize> {
    coordinates: &'a Coordinates<D>,
    elements: SimplicialElements<D>,
}

impl<'a, const D: usize> Simplices<'a, D> {
    /// The coordinates of the nodes of the mesh.
    pub fn coordinates(&self) -> &'a Coordinates<D> {
        self.coordinates
    }
    /// The simplex of each element of the mesh, in the order of the elements.
    pub fn elements(&self) -> &SimplicialElements<D> {
        &self.elements
    }
}

impl<const D: usize> Mesh<D> {
    /// The simplices of the mesh, or nothing unless every block of it is triangles or every
    /// block is tetrahedra.
    pub fn simplices(&self) -> Option<Simplices<'_, D>> {
        let all: Vec<usize> = (0..self.number_of_elements()).collect();
        let elements = self
            .simplices_over(&all)
            .map(SimplicialElements::Triangles)
            .or_else(|| {
                self.simplices_over(&all)
                    .map(SimplicialElements::Tetrahedra)
            })?;
        Some(Simplices {
            coordinates: self.coordinates(),
            elements,
        })
    }
    /// The given elements as simplices with N nodes, or nothing unless every
    /// block of the mesh is triangles (N = 3) or tetrahedra (N = 4).
    pub fn simplices_over<const N: usize>(&self, elements: &[usize]) -> Option<Vec<Simplex<D, N>>> {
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
