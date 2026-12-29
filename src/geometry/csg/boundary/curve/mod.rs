#[cfg(test)]
mod test;

mod intersection;
mod saddle;

use self::saddle::Saddle;
use crate::{
    geometry::{Coordinate, Direction, csg::axis::perpendicular},
    math::{CrossProduct, Quantity},
    units::{Angle, Length},
};

/// A whole line.
pub(super) struct Line {
    /// A point of the line, from which lengths along it are measured.
    pub(super) point: Coordinate<3>,
    /// The unit direction of the line.
    pub(super) direction: Direction<3>,
}

impl Line {
    /// The point of the line at the length along it.
    pub(super) fn point(&self, along: Quantity<Length>) -> Coordinate<3> {
        &self.point + &self.direction * along
    }
}

/// A closed curve, which is gone around once by a full turn of its parameter.
pub(super) enum Loop {
    /// An ellipse, circles among them, with its semi-axes.
    Ellipse {
        /// The center of the ellipse.
        center: Coordinate<3>,
        /// From the center to the end of the longer semi-axis.
        major: Coordinate<3>,
        /// From the center to the end of the shorter semi-axis.
        minor: Coordinate<3>,
    },
    /// A curve of fourth degree on a cylinder, as its height along the axis at each angle about it.
    Saddle(Saddle),
}

impl Loop {
    /// The point of the curve at the parameter.
    pub(super) fn point(&self, parameter: Quantity<Angle>) -> Coordinate<3> {
        match self {
            Self::Ellipse {
                center,
                major,
                minor,
            } => center + major * parameter.cos() + minor * parameter.sin(),
            Self::Saddle(saddle) => saddle.point(parameter),
        }
    }
}

/// Where two surfaces cross, which for planes, spheres and cylinders has a formula.
pub(super) enum Curve {
    /// A whole line.
    Line(Line),
    /// A closed curve.
    Loop(Loop),
}

impl Curve {
    /// Moves the curve by the offset, leaving its parameters as they are.
    pub(super) fn shift(&mut self, offset: &Coordinate<3>) {
        match self {
            Self::Line(line) => line.point += offset,
            Self::Loop(Loop::Ellipse { center, .. }) => *center += offset,
            Self::Loop(Loop::Saddle(saddle)) => saddle.shift(offset),
        }
    }
}

/// Two unit directions that make a right-handed frame with a third.
pub(super) fn frame(normal: &Direction<3>) -> [Direction<3>; 2] {
    let first = perpendicular(normal);
    let second = normal.cross(&first);
    [first, second]
}

fn circle(center: Coordinate<3>, normal: &Direction<3>, radius: Quantity<Length>) -> Curve {
    let [first, second] = frame(normal);
    Curve::Loop(Loop::Ellipse {
        center,
        major: first * radius,
        minor: second * radius,
    })
}

fn line(point: Coordinate<3>, direction: Direction<3>) -> Curve {
    Curve::Line(Line { point, direction })
}
