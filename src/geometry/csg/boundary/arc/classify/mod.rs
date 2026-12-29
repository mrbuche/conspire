use super::{Boundary, Curve, Edge, Fin, at, cut::change};
use crate::{
    geometry::{Coordinate, csg::boundary::curve::frame},
    math::{CrossProduct, Quantity, Scalar},
};
use core::f64::consts::{PI, TAU};

/// How far from an arc the solid is looked at, as a fraction of its size.
const NEAR: Scalar = 1.0e-4;

/// How far from an arc it is looked at, as a fraction of the least radius of a surface there.
const WITHIN: Scalar = 0.1;

/// The angle that is taken as none.
const FLAT: Scalar = 1.0e-6;

/// Where a surface through an arc crosses a small circle about it.
struct Crossing {
    /// The surface that crosses it, by its index among the surfaces.
    surface: usize,
    /// The angle about the arc where it crosses the circle.
    angle: Scalar,
    /// The angle that becomes for a circle of no size, that of the tangent to the surface.
    limit: Scalar,
}

impl Boundary {
    /// What the solid does across a curve at the parameter, where it is on the surfaces, and the
    /// fins of the faces that leave it there, or nothing if the curve is not on the boundary.
    pub(super) fn edge(
        &self,
        curve: &Curve,
        on: &[usize],
        parameter: Scalar,
        length: Scalar,
    ) -> Option<(Edge, Vec<Fin>)> {
        let point = at(curve, parameter);
        let step = length * 1.0e-6;
        let tangent = (at(curve, parameter + step) - at(curve, parameter - step)).normalized();
        let [first, second] = frame(&tangent);
        let bending = on
            .iter()
            .map(|&index| self.surfaces[index].curvature())
            .fold(Quantity::default(), Quantity::max);
        let radius = (self.size * NEAR).min(WITHIN / bending);
        let around = |angle: Scalar| -> Coordinate<3> {
            &point + (&first * angle.cos() + &second * angle.sin()) * radius
        };
        let mut crossings = on
            .iter()
            .flat_map(|&index| {
                let surface = &self.surfaces[index];
                let along = tangent.cross(&surface.normal(&point));
                let toward = (&along * &second).atan2(&along * &first).value();
                let around = &around;
                [toward, toward + PI]
                    .into_iter()
                    .map(move |limit| Crossing {
                        surface: index,
                        angle: change(
                            |angle| (surface.distance(&around(angle)) / radius).value(),
                            limit - 0.5,
                            limit + 0.5,
                        )
                        .rem_euclid(TAU),
                        limit,
                    })
            })
            .collect::<Vec<_>>();
        crossings.sort_by(|a, b| a.angle.total_cmp(&b.angle));
        let mut inside = self.sides(&point);
        let sectors = crossings
            .iter()
            .zip(crossings.iter().cycle().skip(1))
            .map(|(from, to)| {
                let middle = from.angle + 0.5 * (to.angle - from.angle).rem_euclid(TAU);
                let place = around(middle);
                on.iter().for_each(|&index| {
                    inside[index] = self.surfaces[index].distance(&place) < Quantity::default()
                });
                let width = (to.limit - from.limit).rem_euclid(TAU);
                let width = if width > TAU - FLAT { 0.0 } else { width };
                (self.tree.contains(&inside), width)
            })
            .collect::<Vec<_>>();
        let fins = crossings
            .iter()
            .enumerate()
            .filter_map(|(index, crossing)| {
                let before = sectors[(index + sectors.len() - 1) % sectors.len()].0;
                (before != sectors[index].0).then(|| {
                    let into = &first * crossing.limit.cos() + &second * crossing.limit.sin();
                    let out = tangent.cross(&into) * if before { 1.0 } else { -1.0 };
                    let normal = self.surfaces[crossing.surface].normal(&point);
                    Fin {
                        surface: crossing.surface,
                        flipped: (out * normal).value() < 0.0,
                        forward: before,
                    }
                })
            })
            .collect();
        label(sectors).map(|edge| (edge, fins))
    }
}

/// What the sectors around an arc, each inside the solid or not, make of it.
fn label(mut sectors: Vec<(bool, Scalar)>) -> Option<Edge> {
    let start = (0..sectors.len())
        .find(|&i| sectors[i].0 != sectors[(i + sectors.len() - 1) % sectors.len()].0)?;
    sectors.rotate_left(start);
    let mut runs: Vec<(bool, Scalar)> = Vec::new();
    sectors
        .into_iter()
        .for_each(|(inside, width)| match runs.last_mut() {
            Some(run) if run.0 == inside => run.1 += width,
            _ => runs.push((inside, width)),
        });
    Some(if runs.iter().any(|run| run.1 < FLAT) {
        Edge::Cusp
    } else if runs.len() == 2 && (runs[0].1 - PI).abs() < FLAT {
        Edge::Smooth
    } else {
        Edge::Sharp
    })
}
