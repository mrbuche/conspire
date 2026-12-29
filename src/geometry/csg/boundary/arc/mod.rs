#[cfg(test)]
mod test;

mod classify;
mod cut;
mod face;
mod nearest;
mod vertex;

use super::{Boundary, TOLERANCE, curve::Curve, surface::Surface};
use crate::{
    geometry::Coordinate,
    math::{Quantity, Scalar, Tensor},
    units::{Angle, Length},
};
use face::Face;
use vertex::merge;

/// How many places along an arc are tried for where its two surfaces cross most.
const TRIES: usize = 17;

/// How many parts an arc is sampled in.
const SAMPLES: usize = 64;

/// What the solid does across an arc of its boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Edge {
    /// The boundary turns a corner.
    Sharp,
    /// The boundary goes straight on.
    Smooth,
    /// The boundary turns back on itself, the solid or what is outside it coming to no width.
    Cusp,
}

/// The use of an edge by one of the faces that meet at it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Fin {
    /// The surface that the face is on, by its index among the surfaces.
    pub(super) surface: usize,
    /// Whether the normal of the face out of the solid is against that of the surface.
    pub(super) flipped: bool,
    /// Whether the face is on the left of the arc, seen from outside, going from its start.
    pub(super) forward: bool,
}

/// A part of a curve that is on the boundary, with no corner within it.
pub(super) struct Arc {
    /// The curve it is a part of, by its index among the curves.
    curve: usize,
    /// The parameter of the curve where it starts.
    from: Scalar,
    /// The parameter of the curve where it ends, more than where it starts.
    to: Scalar,
    /// Points along it, evenly in its parameter, with both ends among them.
    samples: Vec<Coordinate<3>>,
    /// The most that two samples next to each other are apart.
    spacing: Quantity<Length>,
    /// The indices of the vertices at its start and end, or none if it is all of a loop.
    pub(super) ends: Option<[usize; 2]>,
    /// What the solid does across it.
    pub(super) edge: Edge,
    /// The faces that leave it, in order about it.
    pub(super) fins: Vec<Fin>,
}

impl Arc {
    fn new(
        curve: &Curve,
        index: usize,
        [from, to]: [Scalar; 2],
        (edge, fins): (Edge, Vec<Fin>),
    ) -> Self {
        let samples = (0..=SAMPLES)
            .map(|sample| {
                at(
                    curve,
                    from + (to - from) * sample as Scalar / SAMPLES as Scalar,
                )
            })
            .collect::<Vec<_>>();
        let spacing = samples
            .windows(2)
            .map(|pair| (&pair[1] - &pair[0]).norm())
            .fold(Quantity::default(), Quantity::max);
        Self {
            curve: index,
            from,
            to,
            samples,
            spacing,
            ends: Some([0; 2]),
            edge,
            fins,
        }
    }
}

/// The arcs of a boundary, and the curves that they are parts of.
#[derive(Default)]
pub(super) struct Arcs {
    /// The curves that have arcs.
    curves: Vec<Curve>,
    /// The arcs.
    pub(super) arcs: Vec<Arc>,
    /// The points where arcs end, each shared by all the arcs that end there.
    pub(super) vertices: Vec<Coordinate<3>>,
    /// The faces that the arcs bound.
    pub(super) faces: Vec<Face>,
}

impl Arcs {
    /// The point of the arc at the fraction of the way along its parameter.
    pub(super) fn point(&self, arc: &Arc, fraction: Scalar) -> Coordinate<3> {
        at(
            &self.curves[arc.curve],
            arc.from + (arc.to - arc.from) * fraction,
        )
    }
    /// Moves everything by the offset, leaving the parameters along the curves as they are.
    fn shift(&mut self, offset: &Coordinate<3>) {
        self.curves.iter_mut().for_each(|curve| curve.shift(offset));
        self.arcs
            .iter_mut()
            .flat_map(|arc| arc.samples.iter_mut())
            .chain(self.vertices.iter_mut())
            .for_each(|point| *point += offset);
    }
}

/// The point of a curve at the parameter, which is a length along a line or an angle about a loop.
fn at(curve: &Curve, parameter: Scalar) -> Coordinate<3> {
    match curve {
        Curve::Line(line) => line.point(Quantity::new(parameter)),
        Curve::Loop(closed) => closed.point(Angle::radians(parameter)),
    }
}

impl Boundary {
    /// The arcs where the surfaces cross that are on the boundary.
    ///
    /// They are found with the solid about the origin, so that they are found as closely wherever
    /// it is, and are then moved to where it is.
    pub(super) fn arcs(&self) -> Arcs {
        let back = &self.middle * -1.0;
        let mut found = Self {
            surfaces: self
                .surfaces
                .iter()
                .map(|surface| surface.moved(&back))
                .collect(),
            tree: self.tree.clone(),
            tolerance: self.tolerance,
            size: self.size,
            middle: Coordinate::default(),
            arcs: Arcs::default(),
        }
        .arcs_here();
        found.shift(&self.middle);
        found
    }
    /// The arcs of the solid where it is.
    fn arcs_here(&self) -> Arcs {
        let mut curves = Vec::new();
        let mut arcs = Vec::new();
        self.surfaces.iter().enumerate().for_each(|(i, first)| {
            self.surfaces
                .iter()
                .enumerate()
                .skip(i + 1)
                .for_each(|(j, second)| {
                    first
                        .intersection(second, self.tolerance)
                        .into_iter()
                        .for_each(|curve| {
                            let found = self
                                .parts(&curve, [i, j])
                                .into_iter()
                                .filter_map(|(from, to)| {
                                    let (point, parameter) =
                                        self.crossing(&curve, [first, second], from, to);
                                    let on = self.through(&point);
                                    (on.first() == Some(&i) && on.get(1) == Some(&j))
                                        .then_some(())?;
                                    self.edge(&curve, &on, parameter, to - from)
                                        .filter(|(edge, fins)| {
                                            *edge != Edge::Smooth
                                                || fins.iter().any(|fin| {
                                                    (fin.surface, fin.flipped)
                                                        != (fins[0].surface, fins[0].flipped)
                                                })
                                        })
                                        .map(|sides| {
                                            Arc::new(&curve, curves.len(), [from, to], sides)
                                        })
                                })
                                .collect::<Vec<_>>();
                            if !found.is_empty() {
                                arcs.extend(found);
                                curves.push(curve);
                            }
                        })
                })
        });
        let mut vertices = self.join(&mut arcs);
        merge(&curves, &mut arcs, &mut vertices);
        let mut found = Arcs {
            curves,
            arcs,
            vertices,
            faces: Vec::new(),
        };
        found.faces = self.bounded(&found);
        found
    }
    /// The point of a part of a curve where its two surfaces cross most, and its parameter, which
    /// is the nearest to the middle of those, as a surface that touches the curve at an end of the
    /// part is near it there.
    fn crossing(
        &self,
        curve: &Curve,
        [first, second]: [&Surface; 2],
        from: Scalar,
        to: Scalar,
    ) -> (Coordinate<3>, Scalar) {
        let tries = (0..TRIES)
            .map(|index| {
                let offset = index.div_ceil(2) as Scalar * if index % 2 == 0 { 1.0 } else { -1.0 };
                let parameter = from + (to - from) * (0.5 + offset / TRIES as Scalar);
                let point = at(curve, parameter);
                (first.sine(second, &point), point, parameter)
            })
            .collect::<Vec<_>>();
        let most = tries
            .iter()
            .fold(Quantity::default(), |most, a| a.0.max(most));
        let (_, point, parameter) = tries
            .into_iter()
            .find(|a| a.0 >= most * 0.99)
            .expect("one crosses most");
        (point, parameter)
    }
}
