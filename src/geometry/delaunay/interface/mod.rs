#[cfg(test)]
mod test;

use super::{Delaunay, DelaunayError};
use crate::geometry::{
    Coordinate, Coordinates,
    mesh::{Connectivity, Mesh},
};
use core::array::from_fn;

impl<const D: usize> Delaunay<D> {
    /// The points, which are the nodes.
    pub fn points(&self) -> &Coordinates<D> {
        &self.points
    }
    /// The number of triangles or tetrahedra.
    pub fn number_of_elements(&self) -> usize {
        self.elements
    }
}

macro_rules! interface {
    ($dimension:literal, $nodes:literal, $block:ident) => {
        impl TryFrom<Coordinates<$dimension>> for Delaunay<$dimension> {
            type Error = DelaunayError;
            fn try_from(points: Coordinates<$dimension>) -> Result<Self, Self::Error> {
                Self::new(points)
            }
        }
        impl Delaunay<$dimension> {
            /// The nodes of an element, ordered so that its Jacobian is positive.
            pub fn element(&self, element: usize) -> [usize; $nodes] {
                assert!(element < self.elements, "there is no such element");
                let mut nodes: [usize; $nodes] = from_fn(|slot| self.nodes(element)[slot]);
                if $dimension == 3 {
                    nodes.swap(1, 2)
                }
                nodes
            }
            /// The element containing the point, on its boundary or inside, or none if the point
            /// is outside the convex hull.
            pub fn locate(&self, point: &Coordinate<$dimension>) -> Option<usize> {
                self.find_element(point)
            }
        }
        impl From<Delaunay<$dimension>> for Mesh<$dimension> {
            fn from(delaunay: Delaunay<$dimension>) -> Self {
                let elements: Vec<[usize; $nodes]> = (0..delaunay.elements)
                    .map(|element| delaunay.element(element))
                    .collect();
                (vec![Connectivity::$block(elements.into())], delaunay.points).into()
            }
        }
    };
}

interface!(2, 3, Triangular);
interface!(3, 4, Tetrahedral);
