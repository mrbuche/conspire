#[cfg(test)]
mod test;

use super::{
    super::{DelaunayError, face},
    Constraints, Delaunay,
    crossed::Crossed,
};
use crate::hash::{FxHashMap, FxHashSet};
use core::array::from_fn;

impl Delaunay<3> {
    /// Replaces the tetrahedra that pass through facets until every triangle of every facet is a
    /// face, returning for each slot of each tetrahedron whether the face opposite it is one of
    /// those triangles.
    ///
    /// The segments have to be made up of edges with no point inside their diametral spheres, as
    /// [`conform`](Self::conform) leaves them. Each round takes the crossed parts whose tetrahedra
    /// no other of the round has, and fills what each leaves on either side, so that faces already
    /// recovered stay. An error names a triangle that could not be made a face, and leaves a
    /// triangulation that fills the same space, though it may not be Delaunay.
    pub(super) fn recover(
        &mut self,
        constraints: &Constraints,
    ) -> Result<Vec<[bool; 4]>, DelaunayError> {
        let splits = self.splits_by_segment();
        let walls: FxHashSet<[usize; 3]> = constraints
            .facets
            .iter()
            .flat_map(|facet| self.facet_triangles(facet, &splits))
            .map(|mut triangle| {
                triangle.sort_unstable();
                triangle
            })
            .collect();
        for _ in 0..walls.len() {
            let mut taken = FxHashSet::default();
            let parts: Vec<Crossed> = self
                .crossed(constraints)
                .into_iter()
                .filter(|part| {
                    let free = !part.elements.is_empty()
                        && part.elements.iter().all(|element| !taken.contains(element));
                    if free {
                        taken.extend(part.elements.iter().copied())
                    }
                    free
                })
                .collect();
            if parts.is_empty() {
                break;
            }
            for part in parts {
                let [above, below] = self.shells(&part, &walls);
                let filled = (above.is_closed() && below.is_closed())
                    .then(|| self.wrap(&above).zip(self.wrap(&below)))
                    .flatten();
                let Some((mut filling, other)) = filled else {
                    self.put_finite_first();
                    return Err(DelaunayError::Unrecovered(part.triangles[0]));
                };
                filling.extend(other);
                if let Err(error) = self.splice(&part.elements, &filling) {
                    self.put_finite_first();
                    return Err(error);
                }
            }
            self.put_finite_first();
        }
        if let Some(&triangle) = self.absent(constraints).facets.iter().flatten().next() {
            return Err(DelaunayError::Unrecovered(triangle));
        }
        Ok((0..self.len())
            .map(|element| from_fn(|slot| walls.contains(&face(self.nodes(element), slot))))
            .collect())
    }
    /// Replaces tetrahedra with others that fill the same space, perhaps out of order.
    ///
    /// Nothing is changed, and the triangle of the first face that the filling does not have in
    /// common with the space is the error, if the faces around the filling are not those around
    /// the space.
    fn splice(&mut self, elements: &[usize], filling: &[[usize; 4]]) -> Result<(), DelaunayError> {
        let removed: FxHashSet<usize> = elements.iter().copied().collect();
        let mut unmatched = FxHashMap::default();
        elements.iter().for_each(|&element| {
            (0..4).for_each(|slot| {
                let neighbor = self.neighbors(element)[slot];
                if !removed.contains(&neighbor) {
                    let back = self
                        .neighbors(neighbor)
                        .iter()
                        .position(|&other| other == element)
                        .expect("a neighbor points back");
                    unmatched.insert(face(self.nodes(element), slot), neighbor * 4 + back);
                }
            })
        });
        let mut around: FxHashSet<[usize; 3]> = FxHashSet::default();
        filling.iter().for_each(|nodes| {
            (0..4).for_each(|slot| {
                let side = face(nodes, slot);
                if !around.remove(&side) {
                    around.insert(side);
                }
            })
        });
        let mut different: Vec<[usize; 3]> = around
            .iter()
            .filter(|side| !unmatched.contains_key(*side))
            .chain(unmatched.keys().filter(|side| !around.contains(*side)))
            .copied()
            .collect();
        different.sort_unstable();
        if let Some(&side) = different.first() {
            return Err(DelaunayError::Unrecovered(side));
        }
        elements.iter().for_each(|&element| {
            self.nodes[element * 4] = super::super::DEAD;
            self.generation[element] += 1;
            self.free.push(element)
        });
        filling.iter().for_each(|nodes| {
            let index = self.free.pop().unwrap_or_else(|| {
                self.nodes.resize(self.nodes.len() + 4, 0);
                self.neighbors.resize(self.neighbors.len() + 4, usize::MAX);
                self.generation.push(0);
                self.len() - 1
            });
            self.nodes[index * 4..][..4].copy_from_slice(nodes);
            self.generation[index] += 1;
            (0..4).for_each(|slot| {
                Self::join(&mut self.neighbors, &mut unmatched, nodes, index, slot)
            })
        });
        Ok(())
    }
}
