use super::{Boundary, Curve, Surface, TOLERANCE, at};
use crate::{
    geometry::{Coordinate, Direction},
    math::{Quantity, Scalar, Tensor},
    units::Length,
};
use core::f64::consts::TAU;

/// How many places around a loop are looked at.
const SAMPLES: usize = 720;

/// How many times a bracket is narrowed.
const STEPS: usize = 64;

/// How close, as a fraction of the size of a solid, two cuts of a loop are one, which is coarser
/// than the tolerance as a place where surfaces touch is not found so closely.
pub(super) const SAME: Scalar = 1.0e-7;

impl Boundary {
    /// The parameters that bound each part of the curve between where other surfaces meet it, and
    /// where the two that it is of touch, and whether the one part is all of a loop.
    pub(super) fn parts(&self, curve: &Curve, [i, j]: [usize; 2]) -> (Vec<(Scalar, Scalar)>, bool) {
        let others = self
            .surfaces
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != i && k != j)
            .map(|(_, surface)| surface);
        match curve {
            Curve::Line(line) => {
                let mut cuts = others
                    .flat_map(|surface| surface.along(&line.point, &line.direction, self.tolerance))
                    .collect::<Vec<_>>();
                cuts.sort_by(Quantity::total_cmp);
                cuts.dedup_by(|a, b| (*a - *b).abs() <= self.tolerance);
                let parts = cuts
                    .windows(2)
                    .map(|pair| (pair[0].value(), pair[1].value()))
                    .collect();
                (parts, false)
            }
            Curve::Loop(_) => {
                let mut cuts = others
                    .flat_map(|surface| {
                        zeros(|parameter| {
                            (surface.distance(&at(curve, parameter)) / self.tolerance).value()
                        })
                    })
                    .collect::<Vec<_>>();
                let (first, second) = (&self.surfaces[i], &self.surfaces[j]);
                cuts.extend(zeros(|parameter| {
                    first.sine(second, &at(curve, parameter)).value() / TOLERANCE.sqrt()
                }));
                let near = (self.scale() * SAME).max(self.tolerance);
                around(cuts, |a, b| {
                    let start = at(curve, a);
                    [0.5 * (a + b), b]
                        .into_iter()
                        .all(|parameter| (at(curve, parameter) - &start).norm() <= near)
                })
            }
        }
    }
}

/// The parts of a loop between the cuts, of which those that are the same are one.
fn around(
    mut cuts: Vec<Scalar>,
    same: impl Fn(Scalar, Scalar) -> bool,
) -> (Vec<(Scalar, Scalar)>, bool) {
    cuts.iter_mut().for_each(|cut| *cut = cut.rem_euclid(TAU));
    cuts.sort_by(Scalar::total_cmp);
    cuts.dedup_by(|next, last| same(*last, *next));
    if cuts.len() > 1 && same(cuts[cuts.len() - 1], cuts[0] + TAU) {
        cuts.pop();
    }
    match cuts.first() {
        None => (vec![(0.0, TAU)], true),
        Some(&first) => {
            let parts = cuts
                .iter()
                .copied()
                .zip(cuts.iter().copied().skip(1).chain([first + TAU]))
                .collect();
            (parts, false)
        }
    }
}

/// Where around a loop a function, in units of what is taken as zero, is zero.
///
/// The extremes of the function are found first, so that two zeros close together, or one where it
/// only touches, are between places that are looked at.
fn zeros(function: impl Fn(Scalar) -> Scalar) -> Vec<Scalar> {
    let step = TAU / SAMPLES as Scalar;
    let values = (0..SAMPLES)
        .map(|index| function(step * index as Scalar))
        .collect::<Vec<_>>();
    let mut places = values
        .iter()
        .enumerate()
        .flat_map(|(index, &value)| {
            let parameter = step * index as Scalar;
            let before = values[(index + SAMPLES - 1) % SAMPLES];
            let after = values[(index + 1) % SAMPLES];
            let extreme = if value < before && value <= after {
                Some(least(&function, parameter - step, parameter + step))
            } else if value > before && value >= after {
                Some(least(|p| -function(p), parameter - step, parameter + step))
            } else {
                None
            };
            [Some((parameter, value)), extreme.map(|p| (p, function(p)))]
        })
        .flatten()
        .collect::<Vec<_>>();
    places.sort_by(|a, b| a.0.total_cmp(&b.0));
    let Some(start) = places.iter().position(|place| place.1.abs() > 1.0) else {
        return Vec::new();
    };
    places.rotate_left(start);
    let mut zeros = Vec::new();
    let mut run: Option<(Scalar, Scalar)> = None;
    let mut last = places[0];
    places
        .iter()
        .skip(1)
        .chain(places.first())
        .for_each(|&(parameter, value)| {
            if value.abs() <= 1.0 {
                if run.is_none_or(|(_, least)| value.abs() < least) {
                    run = Some((parameter, value.abs()));
                }
            } else {
                if let Some((zero, _)) = run.take() {
                    zeros.push(zero);
                } else if (value < 0.0) != (last.1 < 0.0) {
                    let to = if parameter < last.0 {
                        parameter + TAU
                    } else {
                        parameter
                    };
                    zeros.push(change(&function, last.0, to));
                }
                last = (parameter, value);
            }
        });
    zeros
}

/// Where between two places a function that has one low point is least.
fn least(function: impl Fn(Scalar) -> Scalar, mut low: Scalar, mut high: Scalar) -> Scalar {
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    for _ in 0..STEPS {
        let [left, right] = [high - ratio * (high - low), low + ratio * (high - low)];
        if function(left) < function(right) {
            high = right;
        } else {
            low = left;
        }
    }
    0.5 * (low + high)
}

/// Where between two places a function changes sign.
pub(super) fn change(
    function: impl Fn(Scalar) -> Scalar,
    mut low: Scalar,
    mut high: Scalar,
) -> Scalar {
    let negative = function(low) < 0.0;
    for _ in 0..STEPS {
        let middle = 0.5 * (low + high);
        if (function(middle) < 0.0) == negative {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

impl Surface {
    /// The lengths along a line at which it meets this surface, unless it lies along it.
    fn along(
        &self,
        point: &Coordinate<3>,
        direction: &Direction<3>,
        tolerance: Quantity<Length>,
    ) -> Vec<Quantity<Length>> {
        let (offset, across, radius) = match self {
            Self::Plane {
                point: base,
                normal,
            } => {
                let cosine = direction * normal;
                return if cosine.abs().value() <= TOLERANCE {
                    Vec::new()
                } else {
                    vec![(base - point) * normal / cosine]
                };
            }
            Self::Sphere { center, radius } => (point - center, direction.clone(), *radius),
            Self::Cylinder {
                point: base,
                axis,
                radius,
            } => {
                let offset = point - base;
                (
                    &offset - axis * (&offset * axis),
                    direction - axis * (direction * axis),
                    *radius,
                )
            }
        };
        let sine = across.norm();
        if sine.value() <= TOLERANCE {
            return Vec::new();
        }
        let unit = across.normalized();
        let middle = -(&offset * &unit);
        let nearest = (offset + unit * middle).norm();
        if nearest > radius + tolerance {
            Vec::new()
        } else if nearest >= radius - tolerance {
            vec![middle / sine]
        } else {
            let half = (radius * radius - nearest * nearest).sqrt();
            vec![(middle - half) / sine, (middle + half) / sine]
        }
    }
}
