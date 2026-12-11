#[cfg(test)]
mod test;

use super::{Delaunay, Predicates};
use crate::geometry::Coordinate;
use core::array::from_fn;

/// The center and radius of the circle or sphere through `D + 1` points, in floating point.
///
/// Where the points are on a line or plane, the result is not finite.
pub(super) fn circumsphere<const D: usize>(vertices: &[[f64; D]]) -> ([f64; D], f64) {
    let origin = vertices[0];
    let mut matrix = [[0.0; D]; D];
    let mut right = [0.0; D];
    vertices[1..].iter().enumerate().for_each(|(row, vertex)| {
        let edge: [f64; D] = from_fn(|axis| vertex[axis] - origin[axis]);
        matrix[row] = edge.map(|x| 2.0 * x);
        right[row] = edge.iter().map(|x| x * x).sum();
    });
    (0..D).for_each(|column| {
        let pivot = (column..D)
            .max_by(|&a, &b| matrix[a][column].abs().total_cmp(&matrix[b][column].abs()))
            .unwrap_or(column);
        matrix.swap(column, pivot);
        right.swap(column, pivot);
        (column + 1..D).for_each(|row| {
            let factor = matrix[row][column] / matrix[column][column];
            (column..D).for_each(|other| matrix[row][other] -= factor * matrix[column][other]);
            right[row] -= factor * right[column]
        })
    });
    let mut offset = [0.0; D];
    (0..D).rev().for_each(|row| {
        let known: f64 = (row + 1..D)
            .map(|other| matrix[row][other] * offset[other])
            .sum();
        offset[row] = (right[row] - known) / matrix[row][row]
    });
    (
        from_fn(|axis| origin[axis] + offset[axis]),
        offset.iter().map(|x| x * x).sum::<f64>().sqrt(),
    )
}

/// The radius of the circle or sphere through the points over the length of their shortest edge.
pub(super) fn radius_edge_ratio<const D: usize>(vertices: &[[f64; D]]) -> f64 {
    let shortest = vertices
        .iter()
        .enumerate()
        .flat_map(|(index, a)| {
            vertices[index + 1..].iter().map(move |b| {
                (0..D)
                    .map(|axis| (a[axis] - b[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
        })
        .fold(f64::INFINITY, f64::min);
    circumsphere(vertices).1 / shortest
}

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    fn vertices(&self, element: usize) -> Vec<[f64; D]> {
        assert!(element < self.elements, "there is no such element");
        self.nodes(element)
            .iter()
            .map(|&node| from_fn(|axis| self.points[node][axis].value()))
            .collect()
    }
    /// The center of the circle or sphere through the nodes of an element, in floating point.
    ///
    /// For an element so flat that its volume is not positive in floating point, it is not
    /// accurate, and may not be finite.
    pub fn circumcenter(&self, element: usize) -> Coordinate<D> {
        circumsphere(&self.vertices(element)).0.into()
    }
    /// The radius of the circle or sphere through the nodes of an element over the length of its
    /// shortest edge, which is smallest for a regular element and large for a flat or needle-like
    /// one, and not accurate or not finite for one that is flatter than floating point resolves.
    pub fn radius_edge_ratio(&self, element: usize) -> f64 {
        radius_edge_ratio(&self.vertices(element))
    }
}
