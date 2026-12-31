#[cfg(test)]
mod test;

use crate::geometry::{
    Coordinate,
    bvh::BoundingVolumeHierarchy,
    mesh::Mesh,
    predicates::{orient2d, orient3d},
};
use core::cmp::Ordering;

const D: usize = 3;
const N: usize = 3;

type Triangle<'a> = [&'a Coordinate<D>; N];

impl Mesh<D> {
    /// The faces whose vertices are collinear, so they have no area.
    pub fn degenerate_faces(&self) -> Vec<usize> {
        let coordinates = self.coordinates();
        self.faces()
            .map(|face| face.map(|node| &coordinates[node]))
            .enumerate()
            .filter_map(|(index, triangle)| spanning_axis(triangle).is_none().then_some(index))
            .collect()
    }
    /// The pairs of faces that meet anywhere other than at the nodes and along the edges they
    /// share, whether they cross, overlap or only touch.
    ///
    /// Faces with no area are left out; see [`Self::degenerate_faces`].
    pub fn self_intersections(&self) -> Vec<[usize; 2]> {
        self.self_intersections_without(&self.degenerate_faces())
    }
    /// [`Self::self_intersections`] for a caller that already has the degenerate faces.
    pub(in crate::geometry::mesh) fn self_intersections_without(
        &self,
        degenerate_faces: &[usize],
    ) -> Vec<[usize; 2]> {
        let coordinates = self.coordinates();
        let faces = self.faces().collect::<Vec<_>>();
        let mut flat = vec![false; faces.len()];
        degenerate_faces.iter().for_each(|&face| flat[face] = true);
        let boxes = self.bounding_boxes();
        let bvh = BoundingVolumeHierarchy::from(self);
        let mut hits = Vec::new();
        for (i, face) in faces.iter().enumerate() {
            for j in bvh.overlapping(&boxes[i]) {
                if j > i
                    && boxes[i].overlaps(&boxes[j])
                    && !flat[i]
                    && !flat[j]
                    && meet_beyond_shared_nodes(*face, faces[j], |node| &coordinates[node])
                {
                    hits.push([i, j]);
                }
            }
        }
        hits
    }
    fn faces(&self) -> impl Iterator<Item = [usize; N]> {
        self.iter()
            .flat_map(|block| block.iter())
            .map(|element| [element[0], element[1], element[2]])
    }
}

fn meet_beyond_shared_nodes<'a>(
    first: [usize; N],
    second: [usize; N],
    point: impl Fn(usize) -> &'a Coordinate<D>,
) -> bool {
    if first.iter().all(|node| second.contains(node)) {
        return true;
    }
    let [a, b, c] = first.map(&point);
    let mut sides = second
        .iter()
        .filter(|node| !first.contains(node))
        .map(|&node| orient3d(a, b, c, point(node)));
    if let Some(side @ (Ordering::Less | Ordering::Greater)) = sides.next()
        && sides.all(|other| other == side)
    {
        return false;
    }
    [(first, second), (second, first)]
        .into_iter()
        .any(|(from, onto)| {
            let triangle = onto.map(&point);
            (0..N).any(|i| {
                let (a, b) = (from[i], from[(i + 1) % N]);
                let corner = |node| onto.iter().position(|&other| other == node);
                match (corner(a), corner(b)) {
                    (Some(_), Some(_)) => false,
                    (Some(at), None) => enters(triangle, at, point(b)),
                    (None, Some(at)) => enters(triangle, at, point(a)),
                    (None, None) => segment_meets([point(a), point(b)], triangle),
                }
            })
        })
}

fn spanning_axis([a, b, c]: Triangle) -> Option<usize> {
    (0..D).find(|&axis| orient2d(a, b, c, axis) != Ordering::Equal)
}

fn flat_axis(triangle: Triangle) -> usize {
    spanning_axis(triangle).expect("a triangle with area has it in some projection")
}

fn enters(triangle: Triangle, corner: usize, end: &Coordinate<D>) -> bool {
    let [apex, a, b] = [0, 1, 2].map(|k| triangle[(corner + k) % N]);
    if orient3d(apex, a, b, end) != Ordering::Equal {
        return false;
    }
    let axis = flat_axis(triangle);
    let turn = orient2d(apex, a, b, axis);
    orient2d(apex, a, end, axis) != turn.reverse() && orient2d(apex, b, end, axis) != turn
}

fn segment_meets(ends: [&Coordinate<D>; 2], triangle: Triangle) -> bool {
    let [a, b, c] = triangle;
    let sides = ends.map(|end| orient3d(a, b, c, end));
    if sides == [Ordering::Equal; 2] {
        segment_meets_in_plane(ends, triangle)
    } else if sides[0] == sides[1] {
        false
    } else {
        let [start, finish] = ends;
        let turns = [0, 1, 2].map(|i| orient3d(start, finish, triangle[i], triangle[(i + 1) % N]));
        !(turns.contains(&Ordering::Less) && turns.contains(&Ordering::Greater))
    }
}

fn segment_meets_in_plane(ends: [&Coordinate<D>; 2], triangle: Triangle) -> bool {
    let axis = flat_axis(triangle);
    let beyond_an_edge = (0..N).any(|i| {
        let [a, b, c] = [0, 1, 2].map(|k| triangle[(i + k) % N]);
        let outside = orient2d(a, b, c, axis).reverse();
        ends.iter().all(|end| orient2d(a, b, end, axis) == outside)
    });
    let [start, finish] = ends;
    let sides = triangle.map(|vertex| orient2d(start, finish, vertex, axis));
    let beside = sides[0] != Ordering::Equal && sides == [sides[0]; N];
    !(beyond_an_edge || beside)
}
