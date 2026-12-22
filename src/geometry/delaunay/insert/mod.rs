#[cfg(test)]
mod test;

use super::{DEAD, Delaunay, DelaunayError, INFINITE, Predicates, Split};
use crate::{
    geometry::{Coordinate, Coordinates},
    hash::FxHashMap,
    math::{Tensor, TensorVec},
};
use core::cmp::Ordering;

/// The simplices whose balls hold a point, with the faces that surround them.
pub(super) struct Cavity {
    pub(super) simplices: Vec<usize>,
    pub(super) boundary: Vec<([usize; 4], usize, usize, usize)>,
}

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    /// Whether the ball of a simplex holds the point of a node, where the ball of an infinite one
    /// is the half space beyond its hull face.
    pub(super) fn conflicts(&self, simplex: usize, node: usize, point: &Coordinate<D>) -> bool {
        match self.infinite(simplex) {
            Some(slot) => match self.orientation(simplex, slot, node, point) {
                Ordering::Equal => self.conflicts(self.neighbors(simplex)[slot], node, point),
                side => side == Ordering::Greater,
            },
            None => {
                let nodes = self.nodes(simplex);
                self.ball_nodes(|slot| {
                    nodes
                        .get(slot)
                        .map_or((node, point), |&other| (other, &self.points[other]))
                }) == Ordering::Greater
            }
        }
    }
    /// Adds a node by replacing the simplices whose balls hold its point with ones that join the
    /// point to the faces around them,[^1]<sup>,</sup>[^2] returning one of those.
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
        self.cavity_from(node, self.walk_to(node, &self.points[node], hint))
    }
    /// The simplices that adding a node would replace, found from the simplex that the walk to
    /// its point ends at, for when that is known already.
    pub(super) fn cavity_from(&self, node: usize, start: usize) -> Result<Cavity, DelaunayError> {
        let point = self.points[node].clone();
        if let Some(&other) = self.nodes(start).iter().find(|&&other| {
            other != INFINITE && (0..D).all(|axis| self.points[other][axis] == point[axis])
        }) {
            return Err(DelaunayError::Duplicate([other.min(node), other.max(node)]));
        }
        if let Some(other) = self.exactly_at(node, &point, start) {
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
    /// The node of a simplex that a node is exactly at, though their coordinates differ, which
    /// is one when the point is on all the faces that meet there. That is so only if one of the two
    /// is placed, since the coordinates of any other are exact.
    fn exactly_at(&self, node: usize, point: &Coordinate<D>, simplex: usize) -> Option<usize> {
        let splits = |node: usize| self.splits.get(node).is_some_and(Option::is_some);
        if self.infinite(simplex).is_some()
            || !(splits(node) || self.nodes(simplex).iter().any(|&other| splits(other)))
        {
            return None;
        }
        let mut off =
            (0..=D).filter(|&slot| self.orientation(simplex, slot, node, point) != Ordering::Equal);
        match (off.next(), off.next()) {
            (Some(slot), None) => Some(self.nodes(simplex)[slot]),
            _ => None,
        }
    }
    /// Replaces the simplices of a cavity with ones joining the node to the faces around it,
    /// returning one of those.
    ///
    /// The slots of the simplices replaced are used for the new ones, then slots that are free,
    /// then new slots, and those that are left over are freed, so no simplex moves.
    pub(super) fn fill(&mut self, cavity: Cavity) -> usize {
        let Cavity {
            simplices: cavity,
            boundary,
        } = cavity;
        let mut indices: Vec<usize> = cavity.iter().copied().take(boundary.len()).collect();
        while indices.len() < boundary.len() {
            let index = self.free.pop().unwrap_or_else(|| {
                self.nodes.resize(self.nodes.len() + D + 1, INFINITE);
                self.neighbors
                    .resize(self.neighbors.len() + D + 1, usize::MAX);
                self.generation.push(1);
                self.len() - 1
            });
            indices.push(index);
        }
        let mut unmatched = FxHashMap::default();
        indices
            .iter()
            .zip(&boundary)
            .for_each(|(&index, &(nodes, slot, outer, back))| {
                let at = index * (D + 1);
                self.nodes[at..=at + D].copy_from_slice(&nodes[..=D]);
                self.neighbors[at + slot] = outer;
                self.neighbors[outer * (D + 1) + back] = index;
                self.generation[index] += 1;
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
        self.created.extend(&indices);
        cavity.iter().skip(boundary.len()).for_each(|&hole| {
            self.nodes[hole * (D + 1)] = DEAD;
            self.generation[hole] += 1;
            self.free.push(hole);
        });
        indices[0]
    }
}

impl Split {
    /// The nodes that the point is placed among.
    pub(super) fn nodes(&self) -> &[usize] {
        match self {
            Self::Segment { ends, .. } => ends,
            Self::Facet { corners, .. } => corners,
        }
    }
    /// The coordinates that the point rounds to.
    fn position(&self, points: &Coordinates<3>) -> Coordinate<3> {
        match *self {
            Self::Segment { ends, fraction } => {
                let [a, b] = ends.map(|end| &points[end]);
                a + &(b - a) * fraction
            }
            Self::Facet {
                corners,
                weights: [s, t],
            } => {
                let [a, b, c] = corners.map(|corner| &points[corner]);
                &(a + &(b - a) * s) + &((c - a) * t)
            }
        }
    }
}

impl Delaunay<3> {
    /// Adds the point of a split and finds what inserting it would replace, or neither if a node
    /// is there already.
    pub(super) fn place(
        &mut self,
        split: Split,
        hint: usize,
    ) -> Result<(usize, Cavity), DelaunayError> {
        if let Split::Facet {
            weights: [s, t], ..
        } = split
        {
            debug_assert!(
                s >= 0.0 && t >= 0.0 && s + t <= 1.0,
                "a point of a facet is in its triangle"
            )
        }
        let node = self.points.len();
        let point = split.position(&self.points);
        self.points.push(point);
        self.splits.resize(node, None);
        self.splits.push(Some(split));
        match self.cavity(node, hint) {
            Ok(cavity) => Ok((node, cavity)),
            Err(error) => {
                self.points.swap_remove(node);
                self.splits.pop();
                Err(error)
            }
        }
    }
}
