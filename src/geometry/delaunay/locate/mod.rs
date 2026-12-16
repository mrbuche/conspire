#[cfg(test)]
mod test;

use super::{Delaunay, INFINITE, Predicates, finite};
use crate::geometry::Coordinate;
use core::cmp::Ordering;

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    /// Walks from a simplex to the finite one containing the point, or if the point is outside the
    /// convex hull, to an infinite one whose hull face the point is beyond.
    ///
    /// It steps across the first face that the point is beyond, which ends because the
    /// triangulation is Delaunay, as it need not in others.[^1]
    ///
    /// A start that is not a simplex, as one that has been freed is not, is replaced by the first
    /// that is.
    ///
    /// [^1]: O. Devillers, S. Pion and M. Teillaud, INRIA Research Report 4120 (2001).
    pub(super) fn walk(&self, point: &Coordinate<D>, start: usize) -> usize {
        self.walk_to(INFINITE, point, start)
    }
    /// [`walk`](Self::walk) to a node, or to a point that is [`INFINITE`] for not being one.
    pub(super) fn walk_to(&self, node: usize, point: &Coordinate<D>, start: usize) -> usize {
        let start = if self.alive(start) {
            start
        } else {
            (0..self.len())
                .find(|&simplex| self.alive(simplex))
                .expect("there is no simplex")
        };
        let mut current = match self.infinite(start) {
            Some(slot) => self.neighbors(start)[slot],
            None => start,
        };
        loop {
            if self.infinite(current).is_some() {
                return current;
            }
            match (0..=D)
                .find(|&slot| self.orientation(current, slot, node, point) == Ordering::Less)
            {
                Some(slot) => current = self.neighbors(current)[slot],
                None => return current,
            }
        }
    }
    /// The element containing the point, if it is in the convex hull.
    pub(super) fn find_element(&self, point: &Coordinate<D>) -> Option<usize> {
        if !finite(point) {
            return None;
        }
        let found = self.walk(point, 0);
        (found < self.elements).then_some(found)
    }
}
