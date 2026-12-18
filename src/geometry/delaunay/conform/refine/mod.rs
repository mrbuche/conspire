#[cfg(test)]
mod test;

use super::super::{Delaunay, quality::circumcenter_of};
use crate::{
    hash::FxHashSet,
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use core::array::from_fn;

/// What [`Delaunay::refine_inside`] is to do.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(not(test), expect(dead_code))]
pub(super) struct Refinement {
    /// The most that the radius of the sphere through the nodes of a tetrahedron is to be of
    /// the size there, above which a point is added at its center.
    pub(super) ratio: f64,
    /// The least that a node of what a point replaces is to be from it, as a fraction of the size.
    pub(super) spacing: f64,
    /// The most points to add.
    pub(super) points: usize,
    /// The most rounds, in each of which every tetrahedron that is bad is considered once.
    pub(super) rounds: usize,
}

/// What [`Delaunay::refine_inside`] did.
#[derive(Debug, Default, PartialEq)]
#[cfg_attr(not(test), expect(dead_code))]
pub(super) struct Refined {
    /// The points added.
    pub(super) added: usize,
    /// The rounds that were made.
    pub(super) rounds: usize,
    /// The tetrahedra with a center that was not in the space they are in.
    pub(super) outside: usize,
    /// The tetrahedra with a center that was too near to a node.
    pub(super) too_near: usize,
    /// The times that a tetrahedron that was refused before was passed over.
    pub(super) passed_over: usize,
    /// The tetrahedra that are too large still.
    pub(super) left: usize,
}

impl Delaunay<3> {
    /// The size at each node, which is the mean length of the edges of walls that meet at it, and
    /// zero for a node that is not of a wall.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) fn nodal_sizes(&self, walls: &FxHashSet<[usize; 3]>) -> Vec<Quantity<Length>> {
        let mut edges: Vec<[usize; 2]> = walls
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [a, c]])
            .collect();
        edges.sort_unstable();
        edges.dedup();
        let mut sums = vec![Quantity::<Length>::default(); self.points.len()];
        let mut counts = vec![0_usize; self.points.len()];
        edges.iter().for_each(|&[a, b]| {
            let length = (&self.points[a] - &self.points[b]).norm();
            [a, b].into_iter().for_each(|node| {
                sums[node] += &length;
                counts[node] += 1;
            })
        });
        sums.into_iter()
            .zip(counts)
            .map(|(sum, count)| sum / count.max(1) as f64)
            .collect()
    }
    /// The size within a tetrahedron, which is the mean of those at its nodes that have one.
    fn size_of(&self, element: usize, sizes: &[Quantity<Length>]) -> Quantity<Length> {
        let known = self
            .nodes(element)
            .iter()
            .map(|&node| sizes[node])
            .filter(|&size| size > Quantity::default())
            .collect::<Vec<_>>();
        known.iter().sum::<Quantity<_>>() / known.len().max(1) as f64
    }
    /// The tetrahedra inside, with the ratio of the radius of the sphere through their nodes to
    /// the size there, that is above a limit.
    fn too_large(
        &self,
        walls: &FxHashSet<[usize; 3]>,
        sizes: &[Quantity<Length>],
        limit: f64,
    ) -> Vec<(f64, usize)> {
        let inside = self.enclosed(&self.marks(walls));
        (0..self.elements)
            .filter(|&element| inside[element])
            .filter_map(|element| {
                let corners = self.vertices(element);
                let center = circumcenter_of(&corners)?;
                let ratio = (&center - corners[0])
                    .norm()
                    .ratio(self.size_of(element, sizes))
                    .value();
                (ratio > limit).then_some((ratio, element))
            })
            .collect()
    }
    /// Adds points at the centers of the tetrahedra inside that are too large, worst first, in
    /// rounds, without crossing a wall, and sets the size at each of them to that where it is.
    ///
    /// A tetrahedron that is refused is not tried again while it is as it was, and a point is
    /// not added if a node of what it replaces is nearer than the spacing allows. The tetrahedra
    /// are put in order first, and again after.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) fn refine_inside(
        &mut self,
        walls: &FxHashSet<[usize; 3]>,
        sizes: &mut Vec<Quantity<Length>>,
        settings: Refinement,
    ) -> Refined {
        let mut refined = Refined::default();
        let mut refused = FxHashSet::<[usize; 4]>::default();
        let key = |delaunay: &Self, element: usize| {
            let mut nodes: [usize; 4] = from_fn(|slot| delaunay.nodes(element)[slot]);
            nodes.sort_unstable();
            nodes
        };
        while refined.rounds < settings.rounds && refined.added < settings.points {
            self.put_finite_first();
            let mut bad = self.too_large(walls, sizes, settings.ratio);
            bad.retain(|&(_, element)| {
                let skip = refused.contains(&key(self, element));
                refined.passed_over += usize::from(skip);
                !skip
            });
            if bad.is_empty() {
                break;
            }
            bad.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let generations: Vec<(usize, u32)> = bad
                .iter()
                .map(|&(_, element)| (element, self.generation[element]))
                .collect();
            refined.rounds += 1;
            let before = refined.added;
            for (element, generation) in generations {
                if refined.added == settings.points {
                    break;
                }
                if !self.alive(element) || self.generation[element] != generation {
                    continue;
                }
                let size = self.size_of(element, sizes);
                let center = {
                    let corners = self.vertices(element);
                    match circumcenter_of(&corners) {
                        Some(center) => center,
                        None => continue,
                    }
                };
                let node = self.points.len();
                match self.cavity_within(element, node, &center, walls) {
                    None => {
                        refused.insert(key(self, element));
                        refined.outside += 1;
                    }
                    Some(cavity) => {
                        let nearest = cavity
                            .simplices
                            .iter()
                            .flat_map(|&simplex| self.nodes(simplex).iter().copied())
                            .map(|other| (&self.points[other] - &center).norm())
                            .reduce(Quantity::min);
                        if nearest.is_some_and(|nearest| nearest < size * settings.spacing) {
                            refused.insert(key(self, element));
                            refined.too_near += 1;
                        } else {
                            self.points.push(center);
                            sizes.push(size);
                            self.fill(cavity);
                            refined.added += 1;
                        }
                    }
                }
            }
            if refined.added == before {
                break;
            }
        }
        self.put_finite_first();
        refined.left = self.too_large(walls, sizes, settings.ratio).len();
        refined
    }
}
