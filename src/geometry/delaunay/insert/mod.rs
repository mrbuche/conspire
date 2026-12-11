#[cfg(test)]
mod test;

use super::{Delaunay, DelaunayError, INFINITE, Predicates};
use crate::{geometry::Coordinate, hash::FxHashMap};
use core::cmp::Ordering;

/// The simplices whose balls hold a point, with the faces that surround them.
pub(super) struct Cavity {
    pub(super) simplices: Vec<usize>,
    boundary: Vec<([usize; 4], usize, usize, usize)>,
}

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    /// Whether the ball of a simplex holds the point of a node, where the ball of an infinite one
    /// is the half space beyond its hull face.
    pub(super) fn conflicts(&self, simplex: usize, node: usize, point: &Coordinate<D>) -> bool {
        match self.infinite(simplex) {
            Some(slot) => match self.orientation(simplex, slot, point) {
                Ordering::Equal => self.conflicts(self.neighbors(simplex)[slot], node, point),
                side => side == Ordering::Greater,
            },
            None => {
                let nodes = self.nodes(simplex);
                Self::ball(
                    |slot| nodes.get(slot).map_or(point, |&other| &self.points[other]),
                    |slot| nodes.get(slot).copied().unwrap_or(node),
                ) == Ordering::Greater
            }
        }
    }
    /// Adds a node by replacing the simplices whose balls hold its point with ones that join the
    /// point to the faces around them,[^1][^2] returning one of those.
    ///
    /// [^1]: A. Bowyer, [Comput. J. **24**, 162 (1981)](https://doi.org/10.1093/comjnl/24.2.162).
    /// [^2]: D. F. Watson, [Comput. J. **24**, 167 (1981)](https://doi.org/10.1093/comjnl/24.2.167).
    pub(super) fn add(&mut self, node: usize, hint: usize) -> Result<usize, DelaunayError> {
        let cavity = self.cavity(node, hint)?;
        Ok(self.fill(cavity))
    }
    /// The simplices that adding a node would replace, found from the simplex near it that the
    /// walk starts from.
    pub(super) fn cavity(&self, node: usize, hint: usize) -> Result<Cavity, DelaunayError> {
        let point = self.points[node].clone();
        let start = self.walk(&point, hint);
        if let Some(&other) = self.nodes(start).iter().find(|&&other| {
            other != INFINITE && (0..D).all(|axis| self.points[other][axis] == point[axis])
        }) {
            return Err(DelaunayError::Duplicate([other.min(node), other.max(node)]));
        }
        let mut tested = FxHashMap::default();
        tested.insert(start, true);
        let mut cavity = vec![start];
        let mut boundary = Vec::new();
        let mut next = 0;
        while let Some(&simplex) = cavity.get(next) {
            next += 1;
            (0..=D).for_each(|slot| {
                let neighbor = self.neighbors(simplex)[slot];
                let inside = *tested.entry(neighbor).or_insert_with(|| {
                    let inside = self.conflicts(neighbor, node, &point);
                    if inside {
                        cavity.push(neighbor)
                    }
                    inside
                });
                if !inside {
                    let mut nodes = [INFINITE; 4];
                    nodes[..=D].copy_from_slice(self.nodes(simplex));
                    nodes[slot] = node;
                    let back = self
                        .neighbors(neighbor)
                        .iter()
                        .position(|&other| other == simplex)
                        .expect("the neighbor does not point back");
                    boundary.push((nodes, slot, neighbor, back));
                }
            })
        }
        Ok(Cavity {
            simplices: cavity,
            boundary,
        })
    }
    /// Replaces the simplices of a cavity with ones joining the node to the faces around it,
    /// returning one of those.
    pub(super) fn fill(&mut self, cavity: Cavity) -> usize {
        let Cavity {
            simplices: mut cavity,
            boundary,
        } = cavity;
        let end = self.len();
        let indices: Vec<usize> = (0..boundary.len())
            .map(|new| {
                cavity
                    .get(new)
                    .copied()
                    .unwrap_or_else(|| end + new - cavity.len())
            })
            .collect();
        let size = (end + boundary.len().saturating_sub(cavity.len())) * (D + 1);
        self.nodes.resize(size, INFINITE);
        self.neighbors.resize(size, usize::MAX);
        let mut unmatched = FxHashMap::default();
        indices
            .iter()
            .zip(&boundary)
            .for_each(|(&index, &(nodes, slot, outer, back))| {
                let at = index * (D + 1);
                self.nodes[at..=at + D].copy_from_slice(&nodes[..=D]);
                self.neighbors[at + slot] = outer;
                self.neighbors[outer * (D + 1) + back] = index;
                (0..=D).filter(|&other| other != slot).for_each(|other| {
                    Self::join(
                        &mut self.neighbors,
                        &mut unmatched,
                        &nodes[..=D],
                        index,
                        other,
                    )
                })
            });
        let mut created = indices[0];
        let mut unused = cavity.split_off(boundary.len().min(cavity.len()));
        unused.sort_unstable_by(|a, b| b.cmp(a));
        unused.into_iter().for_each(|hole| {
            if self.remove(hole) == created {
                created = hole
            }
        });
        created
    }
    /// Removes a simplex that is no longer anyone's neighbor by moving the last one into its
    /// place, returning where that one was.
    fn remove(&mut self, hole: usize) -> usize {
        let last = self.len() - 1;
        if hole != last {
            (0..=D).for_each(|slot| {
                let neighbor = self.neighbors(last)[slot];
                let back = self
                    .neighbors(neighbor)
                    .iter()
                    .position(|&other| other == last)
                    .expect("the neighbor does not point back");
                self.neighbors[neighbor * (D + 1) + back] = hole;
            });
            self.nodes.copy_within(last * (D + 1).., hole * (D + 1));
            self.neighbors.copy_within(last * (D + 1).., hole * (D + 1));
        }
        self.nodes.truncate(last * (D + 1));
        self.neighbors.truncate(last * (D + 1));
        last
    }
}
