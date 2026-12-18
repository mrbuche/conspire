#[cfg(test)]
mod test;

use super::{super::Predicates, Constraints, Delaunay, edges};
use crate::hash::{FxHashMap, FxHashSet};
use core::{array::from_fn, cmp::Ordering};

/// The tetrahedra that pass through part of a facet, joined across their faces, and the triangles
/// of that part, which are not faces because of them.
pub(super) struct Crossed {
    /// The facet, by its place among the constraints.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) facet: usize,
    /// Its triangles, by their nodes in increasing order, in increasing order.
    pub(super) triangles: Vec<[usize; 3]>,
    /// The tetrahedra, in increasing order, which there are none of where the facet is missed for
    /// a point in it that is not one of its own.
    pub(super) elements: Vec<usize>,
}

/// The triangles in sets that are joined across edges that no tetrahedron has.
fn parts(triangles: Vec<[usize; 3]>, open: &FxHashSet<[usize; 2]>) -> Vec<Vec<[usize; 3]>> {
    let mut sharing = FxHashMap::<[usize; 2], Vec<usize>>::default();
    triangles.iter().enumerate().for_each(|(index, &triangle)| {
        edges(triangle)
            .into_iter()
            .for_each(|edge| sharing.entry(edge).or_default().push(index))
    });
    sharing.retain(|edge, sharing| sharing.len() > 1 && open.contains(edge));
    let mut taken = vec![false; triangles.len()];
    (0..triangles.len())
        .filter_map(|first| {
            if taken[first] {
                return None;
            }
            taken[first] = true;
            let mut members = vec![first];
            let mut next = 0;
            while let Some(&member) = members.get(next) {
                next += 1;
                edges(triangles[member])
                    .iter()
                    .filter_map(|edge| sharing.get(edge))
                    .flatten()
                    .for_each(|&other| {
                        if !taken[other] {
                            taken[other] = true;
                            members.push(other)
                        }
                    })
            }
            members.sort_unstable();
            Some(members.iter().map(|&member| triangles[member]).collect())
        })
        .collect()
}

impl Delaunay<3> {
    /// The tetrahedra that pass through the facets that are missing, for those facets whose
    /// segments are all there.
    ///
    /// Missing triangles of a facet that share an edge that no tetrahedron has are passed through
    /// by the same ones. No tetrahedron passes across an edge of one, so one around an edge of the
    /// part, on its side of the edge, is found, and from it the others, across faces that have
    /// nodes on both sides of the facet.
    pub(super) fn crossed(&self, constraints: &Constraints) -> Vec<Crossed> {
        let absent = self.absent(constraints);
        let mut open: FxHashSet<[usize; 2]> = absent
            .facets
            .iter()
            .flatten()
            .flat_map(|&triangle| edges(triangle))
            .collect();
        (0..self.elements).for_each(|element| {
            self.edges_of(element).iter().for_each(|edge| {
                open.remove(edge);
            })
        });
        let parts: Vec<(usize, Vec<[usize; 3]>)> = absent
            .facets
            .into_iter()
            .enumerate()
            .filter(|(_, triangles)| {
                !triangles
                    .iter()
                    .flat_map(|&triangle| edges(triangle))
                    .any(|edge| absent.pieces.contains(&edge))
            })
            .flat_map(|(facet, triangles)| {
                parts(triangles, &open)
                    .into_iter()
                    .map(move |part| (facet, part))
            })
            .collect();
        let mut around: FxHashMap<[usize; 2], Vec<usize>> = parts
            .iter()
            .flat_map(|(_, part)| part.iter().flat_map(|&triangle| edges(triangle)))
            .map(|edge| (edge, Vec::new()))
            .collect();
        (0..self.elements).for_each(|element| {
            self.edges_of(element).into_iter().for_each(|edge| {
                if let Some(elements) = around.get_mut(&edge) {
                    elements.push(element)
                }
            })
        });
        parts
            .into_iter()
            .map(|(facet, triangles)| {
                let elements = self.through(&triangles, &around);
                Crossed {
                    facet,
                    triangles,
                    elements,
                }
            })
            .collect()
    }
    fn edges_of(&self, element: usize) -> [[usize; 2]; 6] {
        let mut nodes: [usize; 4] = from_fn(|slot| self.nodes(element)[slot]);
        nodes.sort_unstable();
        let [a, b, c, d] = nodes;
        [[a, b], [a, c], [a, d], [b, c], [b, d], [c, d]]
    }
    /// The tetrahedra that pass through a facet where a triangle of it is, found from one of the
    /// triangle's edges that is an edge of a tetrahedron.
    fn through(
        &self,
        triangles: &[[usize; 3]],
        around: &FxHashMap<[usize; 2], Vec<usize>>,
    ) -> Vec<usize> {
        let orientation =
            |nodes: [usize; 4]| self.orient_nodes(|slot| (nodes[slot], &self.points[nodes[slot]]));
        let [a, b, c] = triangles[0];
        let side = |node| orientation([a, b, c, node]);
        let crosses = |nodes: &[usize]| {
            let sides: Vec<Ordering> = nodes.iter().map(|&node| side(node)).collect();
            sides.contains(&Ordering::Less) && sides.contains(&Ordering::Greater)
        };
        let start = triangles.iter().find_map(|&triangle| {
            edges(triangle).into_iter().find_map(|edge| {
                let apex = triangle.into_iter().find(|node| !edge.contains(node))?;
                let [from, to] = edge;
                around[&edge].iter().copied().find(|&element| {
                    let mut others = self
                        .nodes(element)
                        .iter()
                        .copied()
                        .filter(|node| !edge.contains(node));
                    let (Some(u), Some(v)) = (others.next(), others.next()) else {
                        return false;
                    };
                    crosses(&[u, v])
                        && orientation([from, to, u, v]) == orientation([from, to, u, apex])
                })
            })
        });
        let Some(start) = start else {
            return Vec::new();
        };
        let mut reached = FxHashSet::default();
        reached.insert(start);
        let mut elements = vec![start];
        let mut next = 0;
        while let Some(&element) = elements.get(next) {
            next += 1;
            (0..4).for_each(|slot| {
                let neighbor = self.neighbors(element)[slot];
                let face: Vec<usize> = (0..4)
                    .filter(|&other| other != slot)
                    .map(|other| self.nodes(element)[other])
                    .collect();
                if neighbor < self.elements && crosses(&face) && reached.insert(neighbor) {
                    elements.push(neighbor)
                }
            })
        }
        elements.sort_unstable();
        elements
    }
}
