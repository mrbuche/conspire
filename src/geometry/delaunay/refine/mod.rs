#[cfg(test)]
mod test;

use super::{
    Delaunay, Predicates, finite,
    insert::Cavity,
    quality::{circumsphere, shortest_edge},
};
use crate::{
    geometry::Coordinate,
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use core::array::from_fn;

/// The settings of [`Delaunay::refine`].
pub struct Refinement {
    /// The ratio of circumradius to shortest edge above which an element is refined.
    pub ratio: f64,
    /// The most points to add.
    pub points: usize,
    /// The most rounds, in each of which every element above the ratio is considered once.
    pub rounds: usize,
}

impl Refinement {
    /// Refinement above a ratio that adds at most the number of points, in at most 64 rounds.
    pub fn new(ratio: f64, points: usize) -> Self {
        Self {
            ratio,
            points,
            rounds: 64,
        }
    }
}

/// What [`Delaunay::refine`] did.
#[derive(Debug, PartialEq)]
pub struct RefinementReport {
    /// The number of points added.
    pub added: usize,
    /// The number of rounds.
    pub rounds: usize,
    /// The number of elements above the ratio or the size at the end, which were left because the center of
    /// their circle or sphere is not finite, outside the convex hull, or too near its boundary.
    pub skipped: usize,
    /// Whether it stopped for lack of anything more to refine, not at a limit.
    pub complete: bool,
}

enum Outcome {
    Added(usize),
    Stale,
    Skipped,
}

impl<const D: usize> Delaunay<D>
where
    Self: Predicates<D>,
{
    /// Adds the center of the circle or sphere of each element whose ratio of circumradius to
    /// shortest edge is above the setting, worst first, in rounds, until no element is left that
    /// can be refined or a limit is reached.
    ///
    /// The convex hull and the points on it do not change: a center that is outside the hull, or
    /// inside the smallest sphere through a face of the hull that its cavity touches, is not
    /// added. Elements next to the hull can stay above the ratio, as can slivers, which a ratio
    /// does not rule out. Nothing guarantees that it stops before a limit.
    ///
    /// Elements are renumbered, and the new points follow the others.
    pub fn refine(&mut self, settings: &Refinement) -> RefinementReport {
        self.refine_with_size(settings, |_| Quantity::new(f64::INFINITY))
    }
    /// [Refines](Self::refine) as well the elements whose circumradius is above the size at the
    /// center of their circle or sphere, which is the largest circumradius wanted there.
    ///
    /// For a regular element the edges are about 1.7 times the circumradius in two dimensions,
    /// and 1.6 times in three. A size that is not a number is no limit, and one that is not
    /// positive cannot be met, so that the limit on points ends the refinement.
    pub fn refine_with_size(
        &mut self,
        settings: &Refinement,
        size: impl Fn(&Coordinate<D>) -> Quantity<Length>,
    ) -> RefinementReport {
        let mut report = RefinementReport {
            added: 0,
            rounds: 0,
            skipped: 0,
            complete: false,
        };
        while report.rounds < settings.rounds {
            report.rounds += 1;
            let mut candidates: Vec<_> = (0..self.elements)
                .filter_map(|element| {
                    let vertices = self.vertices(element);
                    let (center, radius) = circumsphere(&vertices);
                    let ratio = radius.ratio(shortest_edge(&vertices)).value();
                    let large = if finite(&center) {
                        radius.ratio(size(&center)).value()
                    } else {
                        0.0
                    };
                    let badness = (ratio / settings.ratio).max(large);
                    (badness > 1.0 || ratio.is_nan()).then(|| {
                        let mut nodes = self.nodes(element).to_vec();
                        nodes.sort_unstable();
                        (badness, nodes, center)
                    })
                })
                .collect();
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let (mut added, mut skipped, mut hint, mut stopped) = (0, 0, 0, false);
            for (_, nodes, center) in candidates {
                if report.added + added == settings.points {
                    stopped = true;
                    break;
                }
                match self.refine_one(&nodes, center, hint) {
                    Outcome::Added(simplex) => {
                        added += 1;
                        hint = simplex
                    }
                    Outcome::Stale => {}
                    Outcome::Skipped => skipped += 1,
                }
            }
            self.put_finite_first();
            report.added += added;
            report.skipped = skipped;
            if stopped {
                break;
            }
            if added == 0 {
                report.complete = true;
                break;
            }
        }
        report
    }
    fn refine_one(&mut self, nodes: &[usize], center: Coordinate<D>, hint: usize) -> Outcome {
        if !finite(&center) {
            return Outcome::Skipped;
        }
        let node = self.points.len();
        self.points.push(center.clone());
        let outcome = match self.cavity(node, hint) {
            Err(_) => Outcome::Skipped,
            Ok(cavity) if !self.holds(&cavity, nodes) => Outcome::Stale,
            Ok(cavity) if self.crowds(&cavity, &center) => Outcome::Skipped,
            Ok(cavity) => Outcome::Added(self.fill(cavity)),
        };
        if !matches!(outcome, Outcome::Added(_)) {
            self.points.swap_remove(node);
        }
        outcome
    }
    /// Whether the simplex with these sorted nodes is in the cavity, which it is if it is still
    /// there, since a point at the center of its sphere is inside the sphere.
    fn holds(&self, cavity: &Cavity, nodes: &[usize]) -> bool {
        cavity.simplices.iter().any(|&simplex| {
            let mut other = self.nodes(simplex).to_vec();
            other.sort_unstable();
            other == nodes
        })
    }
    /// Whether a point is outside the convex hull or on it, or inside the smallest sphere
    /// through a face of the hull that is on a simplex of its cavity.
    fn crowds(&self, cavity: &Cavity, center: &Coordinate<D>) -> bool {
        cavity.simplices.iter().any(|&simplex| {
            self.infinite(simplex).is_some()
                || (0..=D).any(|slot| {
                    self.infinite(self.neighbors(simplex)[slot]).is_some() && {
                        let nodes: Vec<usize> = (0..=D)
                            .filter(|&other| other != slot)
                            .map(|other| self.nodes(simplex)[other])
                            .collect();
                        let (middle, radius) =
                            Self::face_sphere(from_fn(|other| &self.points[nodes[other]]));
                        (center - &middle).norm_squared() < radius * radius
                    }
                })
        })
    }
}
