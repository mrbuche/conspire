use super::{Curve, Loop};
use crate::geometry::csg::boundary::TOLERANCE;
use crate::{
    geometry::{Coordinate, Direction},
    math::{Quantity, Scalar},
    units::{Angle, Area, Dimensionless, Length},
};
use core::f64::consts::{PI, TAU};

/// The cylinder that a saddle curve is on, and what the other surface makes of its height.
#[derive(Clone)]
pub(super) struct Cylindrical {
    /// A point on the axis, from which heights are measured.
    pub(super) base: Coordinate<3>,
    /// The unit direction of the axis.
    pub(super) axis: Direction<3>,
    /// Two unit directions across the axis, from the first of which angles are measured.
    pub(super) across: [Direction<3>; 2],
    /// The radius of the cylinder.
    pub(super) radius: Quantity<Length>,
    /// The surface that crosses it.
    pub(super) other: Other,
}

/// The surface that a cylinder crosses in a saddle curve.
#[derive(Clone)]
pub(super) enum Other {
    /// A sphere off the axis, with its center toward the first direction across.
    Sphere {
        /// Its radius squared, less those of the cylinder and of its center's distance.
        squared: Quantity<Area>,
        /// How far its center is from the axis.
        offset: Quantity<Length>,
    },
    /// A cylinder that is not parallel, the common normal of the axes being the first across.
    Cylinder {
        /// The radius of the other cylinder.
        radius: Quantity<Length>,
        /// How far the axis is from the other along their common normal, with its sign.
        gap: Quantity<Length>,
        /// The unit part of the axis that is across the other.
        lean: Direction<3>,
        /// The sine of the angle between the axes.
        sine: Quantity<Dimensionless>,
        /// From the point of the other axis to that of this one.
        between: Coordinate<3>,
    },
}

/// The angles about the axis, and the side of the other surface, that a saddle curve goes through.
enum Turn {
    /// All the way around, on one of the two sides.
    Around {
        /// Which of the two heights is taken, as a sign.
        side: Scalar,
    },
    /// Between two angles, out on one side and back on the other.
    Across {
        /// The angle halfway between the two.
        middle: Quantity<Angle>,
        /// Half of the angle between the two.
        half: Quantity<Angle>,
    },
}

/// A saddle curve, or the part of one that is closed.
pub(in crate::geometry::csg::boundary) struct Saddle {
    /// The cylinder it is on, and what crosses that.
    on: Cylindrical,
    /// What of the cylinder it goes through.
    turn: Turn,
}

impl Saddle {
    pub(super) fn shift(&mut self, offset: &Coordinate<3>) {
        self.on.base += offset;
    }
    pub(super) fn point(&self, parameter: Quantity<Angle>) -> Coordinate<3> {
        let (angle, side) = match self.turn {
            Turn::Around { side } => (parameter, side),
            Turn::Across { middle, half } => (
                middle - half * parameter.cos(),
                parameter.sin().value().signum(),
            ),
        };
        let Cylindrical {
            base,
            axis,
            across,
            radius,
            other,
        } = &self.on;
        let radial = &across[0] * angle.cos() + &across[1] * angle.sin();
        let on_axis = base + &radial * radius;
        let (height, reach) = match other {
            Other::Sphere { squared, offset } => (
                Quantity::default(),
                (squared + offset * radius * (angle.cos() * 2.0))
                    .max(Quantity::default())
                    .sqrt(),
            ),
            Other::Cylinder {
                radius: other_radius,
                gap,
                lean,
                sine,
                between,
            } => {
                let off = gap + radius * angle.cos();
                (
                    (between + radial * radius) * lean * -1.0 / *sine,
                    (other_radius * other_radius - off * off)
                        .max(Quantity::default())
                        .sqrt()
                        / *sine,
                )
            }
        };
        on_axis + axis * (height + reach * side)
    }
}

/// The saddle curves of a cylinder, which are where the cosine of the angle about its axis is
/// between the two.
pub(super) fn saddles(
    on: Cylindrical,
    least: Quantity<Dimensionless>,
    most: Quantity<Dimensionless>,
) -> Vec<Curve> {
    if least.value() >= 1.0 - TOLERANCE || most.value() <= -1.0 + TOLERANCE {
        return Vec::new();
    }
    let [least, most] = [least, most].map(|cosine| {
        if (cosine.value().abs() - 1.0).abs() <= TOLERANCE {
            Dimensionless::of(cosine.value().signum())
        } else {
            cosine
        }
    });
    let turns = match (least.value() > -1.0, most.value() < 1.0) {
        (false, false) => vec![Turn::Around { side: -1.0 }, Turn::Around { side: 1.0 }],
        (false, true) => {
            vec![Turn::Across {
                middle: Angle::radians(PI),
                half: Angle::radians(PI) - most.acos(),
            }]
        }
        (true, false) => vec![Turn::Across {
            middle: Angle::radians(0.0),
            half: least.acos(),
        }],
        (true, true) => {
            let (from, to) = (most.acos(), least.acos());
            let (middle, half) = ((from + to) * 0.5, (to - from) * 0.5);
            vec![
                Turn::Across { middle, half },
                Turn::Across {
                    middle: Angle::radians(TAU) - middle,
                    half,
                },
            ]
        }
    };
    turns
        .into_iter()
        .map(|turn| {
            Curve::Loop(Loop::Saddle(Saddle {
                on: on.clone(),
                turn,
            }))
        })
        .collect()
}
