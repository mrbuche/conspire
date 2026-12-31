#[cfg(test)]
mod test;

use super::{Delaunay, DelaunayError, INFINITE, Predicates, face, finite, order::insertion_order};
use crate::{geometry::Coordinates, hash::FxHashMap, math::Tensor};
use core::cmp::Ordering;

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    pub(super) fn new(points: Coordinates<D>) -> Result<Self, DelaunayError> {
        let order = insertion_order(&points);
        Self::build(points, order)
    }
    /// Starts from one simplex and inserts the other points in the order given, which changes
    /// nothing about the simplices that result.
    pub(super) fn build(
        points: Coordinates<D>,
        order: impl IntoIterator<Item = usize>,
    ) -> Result<Self, DelaunayError> {
        if let Some(point) = (0..points.len()).find(|&point| !finite(&points[point])) {
            return Err(DelaunayError::NonFinite(point));
        }
        if points.len() <= D {
            return Err(DelaunayError::Flat);
        }
        let mut first = Self::first(&points)?;
        if Self::orient(|slot| &points[first[slot]]) == Ordering::Less {
            first.swap(1, 2);
        }
        let mut delaunay = Self::from_simplices(points, first.clone());
        let mut hint = 0;
        for node in order {
            if !first.contains(&node) {
                hint = delaunay.add(node, hint)?;
            }
        }
        delaunay.put_finite_first();
        Ok(delaunay)
    }
    /// The triangulation with these finite simplices, which must be positively oriented and fill
    /// their convex hull.
    pub(super) fn from_simplices(points: Coordinates<D>, mut nodes: Vec<usize>) -> Self {
        let mut open = FxHashMap::default();
        nodes.chunks_exact(D + 1).for_each(|simplex| {
            (0..=D).for_each(|slot| {
                let key = face(simplex, slot);
                if open.remove(&key).is_none() {
                    open.insert(key, (simplex, slot));
                }
            })
        });
        let infinite: Vec<usize> = open
            .into_values()
            .flat_map(|(simplex, slot)| {
                let mut simplex = simplex.to_vec();
                simplex[slot] = INFINITE;
                simplex.swap((slot + 1) % (D + 1), (slot + 2) % (D + 1));
                simplex
            })
            .collect();
        let elements = nodes.len() / (D + 1);
        nodes.extend(infinite);
        let mut neighbors = vec![usize::MAX; nodes.len()];
        let mut unmatched = FxHashMap::<[usize; 3], usize>::default();
        nodes
            .chunks_exact(D + 1)
            .enumerate()
            .for_each(|(index, simplex)| {
                (0..=D).for_each(|slot| {
                    Self::join(&mut neighbors, &mut unmatched, simplex, index, slot)
                })
            });
        let generation = vec![1; nodes.len() / (D + 1)];
        Self {
            points,
            nodes,
            neighbors,
            elements,
            free: Vec::new(),
            generation,
            created: Vec::new(),
            splits: Vec::new(),
        }
    }
    /// Makes the slots compact, with the finite simplices first, and returns where each slot went.
    pub(super) fn put_finite_first(&mut self) -> Vec<usize> {
        let (mut order, infinite): (Vec<usize>, Vec<usize>) = (0..self.len())
            .filter(|&simplex| self.alive(simplex))
            .partition(|&simplex| self.infinite(simplex).is_none());
        self.elements = order.len();
        order.extend(infinite);
        let mut place = vec![usize::MAX; self.len()];
        order
            .iter()
            .enumerate()
            .for_each(|(new, &old)| place[old] = new);
        self.nodes = order
            .iter()
            .flat_map(|&old| self.nodes(old))
            .copied()
            .collect();
        self.neighbors = order
            .iter()
            .flat_map(|&old| self.neighbors(old))
            .map(|&neighbor| place[neighbor])
            .collect();
        self.free.clear();
        self.created.clear();
        self.generation = vec![1; order.len()];
        place
    }
}
