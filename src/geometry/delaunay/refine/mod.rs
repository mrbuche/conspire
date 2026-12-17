#[cfg(test)]
mod test;

use super::{
    Delaunay, INFINITE, Predicates, finite,
    insert::Cavity,
    quality::{circumsphere, shortest_edge},
};
use crate::{
    geometry::Coordinate,
    hash::FxHashSet,
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use core::{array::from_fn, cmp::Ordering};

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
    /// The number of rounds, including one that begins as the limit on points is reached and
    /// ends at once.
    pub rounds: usize,
    /// The number of elements above the ratio or the size at the end, which were left because
    /// the center of their circle or sphere is not finite, is rounded out of it, is outside the
    /// convex hull, or is too near its boundary.
    ///
    /// It is exact if `complete`. Otherwise it is what the last round left, which can include an
    /// element that a later insertion in that round destroyed, and leaves out the elements after
    /// the limit on points.
    pub skipped: usize,
    /// Whether it stopped for lack of anything more to refine, not at a limit. A round that
    /// refines everything is not known to have done so until another round finds nothing, so the
    /// last round the limit allows does not complete it.
    pub complete: bool,
}

/// The sorted nodes of a simplex, padded.
pub(super) fn key(nodes: &[usize]) -> [usize; 4] {
    let mut key = [INFINITE; 4];
    key[..nodes.len()].copy_from_slice(nodes);
    key[..nodes.len()].sort_unstable();
    key
}

/// Whether a squared distance is less than a squared radius, or cannot be told because one of them
/// is not a number, as for a face with no sphere.
fn encroached<T: PartialOrd>(distance: T, radius: T) -> bool {
    !matches!(
        distance.partial_cmp(&radius),
        Some(Ordering::Greater | Ordering::Equal)
    )
}

enum Outcome {
    Added(usize),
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
        self.refine_where(settings, size, |delaunay, simplex| {
            delaunay.infinite(simplex).is_none()
        })
    }
    /// Refinement of the simplices for which `inside` is true, which is false for every infinite
    /// simplex, and which holds for every simplex that an insertion creates inside a cavity
    /// of simplices it holds for. The faces between those simplices and the others do not change,
    /// as the hull does not in [`refine`](Self::refine).
    pub(super) fn refine_where(
        &mut self,
        settings: &Refinement,
        size: impl Fn(&Coordinate<D>) -> Quantity<Length>,
        inside: impl Fn(&Self, usize) -> bool,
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
                .filter(|&element| inside(self, element))
                .filter_map(|element| {
                    let vertices = self.vertices(element);
                    let (center, radius) = circumsphere(&vertices);
                    let ratio = radius.ratio(shortest_edge(&vertices)).value();
                    let large = if finite(&center) {
                        let wanted = size(&center);
                        if wanted.is_nan() {
                            0.0
                        } else if wanted > Quantity::default() {
                            radius.ratio(wanted).value()
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        0.0
                    };
                    let badness = (ratio / settings.ratio).max(large);
                    (badness > 1.0 || ratio.is_nan())
                        .then(|| (badness, key(self.nodes(element)), center))
                })
                .collect();
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let (mut added, mut skipped, mut hint, mut stopped) = (0, 0, 0, false);
            let mut destroyed = FxHashSet::default();
            for (_, nodes, center) in candidates {
                if report.added + added == settings.points {
                    stopped = true;
                    break;
                }
                if destroyed.contains(&nodes) {
                    continue;
                }
                match self.refine_one(&nodes, center, hint, &mut destroyed, &inside) {
                    Outcome::Added(simplex) => {
                        added += 1;
                        hint = simplex
                    }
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
    /// Adds the center of the sphere of a simplex. It is not added if it is in a simplex that is
    /// not inside, which a cavity would only show crowds it, or if the simplex was destroyed by an
    /// insertion before, which it was if it is in the set, to which the simplices that an insertion
    /// replaces are added. A simplex that is not in the cavity of its own center is skipped, as
    /// rounding can place a center outside its sphere.
    fn refine_one(
        &mut self,
        nodes: &[usize; 4],
        center: Coordinate<D>,
        hint: usize,
        destroyed: &mut FxHashSet<[usize; 4]>,
        inside: &impl Fn(&Self, usize) -> bool,
    ) -> Outcome {
        if !finite(&center) {
            return Outcome::Skipped;
        }
        let start = self.walk(&center, hint);
        if !inside(self, start) {
            return Outcome::Skipped;
        }
        let node = self.points.len();
        self.points.push(center.clone());
        let outcome = match self.cavity_from(node, start) {
            Err(_) => Outcome::Skipped,
            Ok(cavity) if !self.holds(&cavity, &nodes[..=D]) => Outcome::Skipped,
            Ok(cavity) if self.crowds(&cavity, &center, inside) => Outcome::Skipped,
            Ok(cavity) => {
                destroyed.extend(
                    cavity
                        .simplices
                        .iter()
                        .map(|&simplex| key(self.nodes(simplex))),
                );
                Outcome::Added(self.fill(cavity))
            }
        };
        if !matches!(outcome, Outcome::Added(_)) {
            self.points.swap_remove(node);
        }
        outcome
    }
    /// Whether the simplex with these sorted nodes is in the cavity, which it is if it is still
    /// there, since a point at the center of its sphere is inside the sphere, unless rounding has
    /// moved the center out.
    fn holds(&self, cavity: &Cavity, nodes: &[usize]) -> bool {
        cavity.simplices.iter().any(|&simplex| {
            let mut other = self.nodes(simplex).to_vec();
            other.sort_unstable();
            other == nodes
        })
    }
    /// Whether a point is in a simplex that is not inside, which includes being outside the convex
    /// hull or on it, or inside the smallest sphere through a face between a simplex of its cavity
    /// and one that is not inside.
    fn crowds(
        &self,
        cavity: &Cavity,
        center: &Coordinate<D>,
        inside: &impl Fn(&Self, usize) -> bool,
    ) -> bool {
        cavity.simplices.iter().any(|&simplex| {
            !inside(self, simplex)
                || (0..=D).any(|slot| {
                    !inside(self, self.neighbors(simplex)[slot]) && {
                        let nodes: Vec<usize> = (0..=D)
                            .filter(|&other| other != slot)
                            .map(|other| self.nodes(simplex)[other])
                            .collect();
                        let (middle, radius) =
                            Self::face_sphere(from_fn(|other| &self.points[nodes[other]]));
                        encroached((center - &middle).norm_squared(), radius * radius)
                    }
                })
        })
    }
}
