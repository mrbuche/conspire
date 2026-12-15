#[cfg(test)]
mod test;

use crate::{
    geometry::{Coordinate, predicates::orient3d},
    math::{CrossProduct, Quantity, Reference, Tensor, TensorRank1},
    units::{Angle, Dimensionless},
};
use core::{cmp::Ordering, f64::consts::PI};

/// The edges of a tetrahedron as pairs of its nodes, each with the two nodes that the faces on it
/// are opposite to.
pub(super) const EDGES: [([usize; 2], [usize; 2]); 6] = [
    ([0, 1], [2, 3]),
    ([0, 2], [1, 3]),
    ([0, 3], [1, 2]),
    ([1, 2], [0, 3]),
    ([1, 3], [0, 2]),
    ([2, 3], [0, 1]),
];

/// The nodes of the face opposite each node.
const OPPOSITE: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

type Direction = TensorRank1<3, Reference, Dimensionless>;

/// The dihedral angles of a tetrahedron at its edges, in the order of [`EDGES`].
///
/// None if a face of it has no area. One with volume zero but no such face, four nodes on a plane,
/// has angles of zero and a half turn.
pub(super) fn dihedral_angles(points: [&Coordinate<3>; 4]) -> Option<[Quantity<Angle>; 6]> {
    let way = orient3d(points[0], points[1], points[2], points[3]);
    let [first, second, third, fourth] = [0, 1, 2, 3].map(|node| outward(points, node, way));
    let normals = [first?, second?, third?, fourth?];
    Some(EDGES.map(|(_, [first, second])| {
        let cosine = normals[first].full_contraction(&normals[second]);
        Angle::radians(PI) - Dimensionless::of(cosine.clamp(-1.0, 1.0)).acos()
    }))
}

/// The smallest dihedral angle of a tetrahedron, which is zero where a face of it has no area.
pub(super) fn smallest(points: [&Coordinate<3>; 4]) -> Quantity<Angle> {
    dihedral_angles(points).map_or(Angle::radians(0.0), |angles| {
        angles
            .into_iter()
            .fold(Angle::radians(f64::INFINITY), Quantity::min)
    })
}

/// The largest dihedral angle of a tetrahedron, which is a half turn where a face of it has no area.
pub(super) fn largest(points: [&Coordinate<3>; 4]) -> Quantity<Angle> {
    dihedral_angles(points).map_or(Angle::radians(PI), |angles| {
        angles
            .into_iter()
            .fold(Angle::radians(f64::NEG_INFINITY), Quantity::max)
    })
}

/// The direction of the face opposite a node, away from the node, if the face has an area.
///
/// Which way it points is found from the way that the nodes are turned, which is exact, and not
/// from where the node is, which for a tetrahedron that is almost flat is a matter of rounding.
/// For one that is flat, there is no way, and it is the latter.
fn outward(points: [&Coordinate<3>; 4], node: usize, way: Ordering) -> Option<Direction> {
    let [a, b, c] = OPPOSITE[node].map(|other| points[other]);
    let normal = (b - a).cross(&(c - a));
    let area = normal.norm().value();
    if !(area > 0.0 && area.is_finite()) {
        return None;
    }
    let normal = normal.normalized();
    Some(match way {
        Ordering::Less if node.is_multiple_of(2) => normal,
        Ordering::Greater if !node.is_multiple_of(2) => normal,
        Ordering::Less | Ordering::Greater => -normal,
        Ordering::Equal => {
            let toward = (a - points[node]).normalized();
            if normal.full_contraction(&toward) < 0.0 {
                -normal
            } else {
                normal
            }
        }
    })
}
