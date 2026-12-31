#[cfg(test)]
mod test;

mod settings;
mod size;

pub use settings::{Interior, InteriorReport, Sizing};

use super::super::{Delaunay, quality::circumcenter_of};
use crate::{
    hash::FxHashSet,
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use core::mem::take;

impl Delaunay<3> {
    /// The tetrahedra of those given with the ratio of the radius of the sphere through their
    /// nodes to the size there, that is above a limit.
    fn too_large_of(
        &self,
        elements: impl Iterator<Item = usize>,
        sizes: &[Quantity<Length>],
        limit: f64,
    ) -> Vec<(f64, usize)> {
        elements
            .filter_map(|element| {
                let corners = self.vertices(element);
                let center = circumcenter_of(&corners)?;
                let size = self.size_of(element, sizes);
                if size <= Quantity::default() {
                    return None;
                }
                let ratio = (&center - corners[0]).norm().ratio(size).value();
                (ratio > limit).then_some((ratio, element))
            })
            .collect()
    }
    /// The tetrahedra inside that are [too large](Self::too_large_of).
    fn too_large(
        &self,
        walls: &FxHashSet<[usize; 3]>,
        sizes: &[Quantity<Length>],
        limit: f64,
    ) -> Vec<(f64, usize)> {
        let inside = self.enclosed(&self.marks(walls));
        let elements = (0..self.elements).filter(|&element| inside[element]);
        self.too_large_of(elements, sizes, limit)
    }
    /// Adds points at the centers of the tetrahedra inside that are too large, worst first, in
    /// rounds, without crossing a wall, and sets the size at each of them to that where it is.
    ///
    /// A tetrahedron that is refused is not tried again while it has the same nodes, and a point is
    /// not added if a node of what it replaces is nearer than the spacing allows. The tetrahedra
    /// are put in order first, and again after each round.
    pub(super) fn refine_inside(
        &mut self,
        walls: &FxHashSet<[usize; 3]>,
        sizes: &mut Vec<Quantity<Length>>,
        settings: Interior,
    ) -> InteriorReport {
        let mut refined = InteriorReport::default();
        let mut stalled = false;
        let mut refused = Vec::new();
        self.put_finite_first();
        let mut bad = self.too_large(walls, sizes, settings.ratio);
        while refined.rounds < settings.rounds && refined.added < settings.points {
            refined.passed_over += refused.len();
            if bad.is_empty() {
                break;
            }
            bad.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let generations = bad
                .iter()
                .map(|&(_, element)| (element, self.generation[element]))
                .collect::<Vec<_>>();
            refined.rounds += 1;
            let before = refined.added;
            for (element, generation) in generations {
                if refined.added == settings.points {
                    break;
                }
                if !self.alive(element) || self.generation[element] != generation {
                    continue;
                }
                let center = {
                    let corners = self.vertices(element);
                    match circumcenter_of(&corners) {
                        Some(center) => center,
                        None => continue,
                    }
                };
                let node = self.points.len();
                let radius = (&center - self.vertices(element)[0]).norm();
                if self
                    .holder(element, node, &center, walls)
                    .is_some_and(|holder| {
                        radius < self.size_in(holder, &center, sizes) * settings.spacing
                    })
                {
                    refused.push((element, generation));
                    refined.too_near += 1;
                    continue;
                }
                match self.cavity_within(element, node, &center, walls) {
                    None => {
                        refused.push((element, generation));
                        refined.outside += 1;
                    }
                    Some(cavity) => {
                        let size = self.size_at(&cavity, node, &center, sizes);
                        let nearest = cavity
                            .simplices
                            .iter()
                            .flat_map(|&simplex| self.nodes(simplex).iter().copied())
                            .map(|other| (&self.points[other] - &center).norm())
                            .reduce(Quantity::min);
                        if nearest.is_some_and(|nearest| nearest < size * settings.spacing) {
                            refused.push((element, generation));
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
                stalled = true;
                break;
            }
            let mut made = take(&mut self.created);
            made.sort_unstable();
            made.dedup();
            made.retain(|&element| self.alive(element));
            bad = self.too_large_of(made.into_iter(), sizes, settings.ratio);
            refused.retain(|&slot| self.current(&[slot]));
            let place = self.put_finite_first();
            bad.iter_mut()
                .for_each(|(_, element)| *element = place[*element]);
            refused.iter_mut().for_each(|(element, generation)| {
                *element = place[*element];
                *generation = self.generation[*element];
            });
        }
        self.put_finite_first();
        refined.left = self.too_large(walls, sizes, settings.ratio).len();
        refined.limited = refined.left > 0
            && !stalled
            && (refined.added == settings.points || refined.rounds == settings.rounds);
        refined
    }
}
