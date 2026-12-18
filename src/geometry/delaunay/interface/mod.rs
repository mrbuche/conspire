#[cfg(test)]
mod test;

use super::{Delaunay, DelaunayError, finite};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::{Connectivity, Mesh},
    },
    math::{Tensor, TensorVec},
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
            /// Adds a point as the next node, returning its index, which is the number of points
            /// before it. Elements are renumbered, so earlier indices of them are no longer valid.
            ///
            /// The triangulation is the one that building from all the points would give, but for the
            /// points that `conform` has added on segments, which are decided at their exact places.
            /// A point outside the convex hull enlarges it.
            ///
            /// Each call takes time linear in the number of elements, to keep the finite ones
            /// first, so inserting many points is better done by building from all of them. A
            /// point equal to another is an error, [`DelaunayError::Duplicate`] with the index of
            /// the other and the one the point would have had.
            pub fn insert(
                &mut self,
                point: Coordinate<$dimension>,
            ) -> Result<usize, DelaunayError> {
                let node = self.points.len();
                if !finite(&point) {
                    return Err(DelaunayError::NonFinite(node));
                }
                self.points.push(point);
                match self.add(node, 0) {
                    Ok(_) => {
                        self.put_finite_first();
                        Ok(node)
                    }
                    Err(error) => {
                        self.points.swap_remove(node);
                        Err(error)
                    }
                }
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
