#[cfg(test)]
mod test;

use super::{Delaunay, Predicates, finite};
use crate::{
    geometry::Coordinate,
    math::{Quantity, Reference, Tensor, TensorRank1, TensorRank2},
    units::{Area, Length},
};
use core::array::from_fn;

/// How far from the same distance to each node a circumcenter can be, against the radius, and be
/// taken as found.
const ACCURACY: f64 = 1e-6;

/// The center and radius of the circle or sphere through `D + 1` points, in floating point.
///
/// Where the points are on a line or plane, the result is not finite.
pub(super) fn circumsphere<const D: usize>(
    vertices: &[&Coordinate<D>],
) -> (Coordinate<D>, Quantity<Length>) {
    let origin = vertices[0];
    let edges: [Coordinate<D>; D] = from_fn(|row| vertices[row + 1] - origin);
    let matrix = TensorRank2::from(from_fn(|row| from_fn(|column| edges[row][column] * 2.0)));
    let right = TensorRank1::<_, Reference, Area>::from(from_fn(|row| edges[row].norm_squared()));
    let offset = matrix.inverse() * right;
    (origin + &offset, offset.norm())
}

/// The radius of the circle or sphere through the points over the length of their shortest edge.
pub(super) fn radius_edge_ratio<const D: usize>(vertices: &[&Coordinate<D>]) -> f64 {
    circumsphere(vertices)
        .1
        .ratio(shortest_edge(vertices))
        .value()
}

/// The length of the shortest edge between any two of the points.
pub(super) fn shortest_edge<const D: usize>(vertices: &[&Coordinate<D>]) -> Quantity<Length> {
    vertices
        .iter()
        .enumerate()
        .flat_map(|(index, &a)| vertices[index + 1..].iter().map(move |&b| (a - b).norm()))
        .reduce(|shortest, edge| if edge < shortest { edge } else { shortest })
        .expect("there are edges")
}

/// The center of the sphere through the vertices of a tetrahedron, if it is finite and as far from
/// each vertex as from the first, which it is not if the tetrahedron is so flat that rounding
/// has put it elsewhere.
pub(super) fn circumcenter_of(vertices: &[&Coordinate<3>]) -> Option<Coordinate<3>> {
    let (center, radius) = circumsphere(vertices);
    (finite(&center)
        && vertices[1..]
            .iter()
            .all(|&vertex| ((&center - vertex).norm() - radius).abs() <= radius * ACCURACY))
    .then_some(center)
}

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    pub(super) fn vertices(&self, element: usize) -> Vec<&Coordinate<D>> {
        assert!(self.is_finite(element), "there is no such element");
        self.nodes(element)
            .iter()
            .map(|&node| &self.points[node])
            .collect()
    }
    /// The center of the circle or sphere through the nodes of an element, in floating point.
    ///
    /// For an element so flat that its volume is not positive in floating point, it is not
    /// accurate, and may not be finite.
    pub fn circumcenter(&self, element: usize) -> Coordinate<D> {
        circumsphere(&self.vertices(element)).0
    }
    /// The radius of the circle or sphere through the nodes of an element over the length of its
    /// shortest edge, which is smallest for a regular element and large for a flat or needle-like
    /// one, and not accurate or not finite for one that is flatter than floating point resolves.
    pub fn radius_edge_ratio(&self, element: usize) -> f64 {
        radius_edge_ratio(&self.vertices(element))
    }
}

impl Delaunay<3> {
    /// The vertices of a finite tetrahedron.
    pub(super) fn corners(&self, element: usize) -> [&Coordinate<3>; 4] {
        assert!(self.is_finite(element), "there is no such element");
        let nodes = self.nodes(element);
        from_fn(|corner| &self.points[nodes[corner]])
    }
}
