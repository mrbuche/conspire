#[cfg(test)]
mod test;

use super::{super::curve::frame, Arcs, Boundary, Surface};
use crate::{
    geometry::{Coordinate, Direction},
    math::{Scalar, Tensor},
    units::Angle,
};
use core::f64::consts::TAU;

/// How far from a vertex, as a fraction of the size of a solid, the edges there are told apart.
const NEAR: Scalar = 1.0e-4;

/// How many parts an arc is followed in, to find which loops are within which.
const PARTS: usize = 512;

/// An arc of a loop, and whether it is walked from its start.
pub(super) type Step = (usize, bool);

/// A connected part of a surface that is on the boundary.
pub(in crate::geometry::csg::boundary) struct Face {
    /// The surface it is on, by its index among the surfaces.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) surface: usize,
    /// Whether its normal out of the solid is against that of the surface.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) flipped: bool,
    /// Its edges, in closed walks that keep it on their left, seen from outside.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) loops: Vec<Vec<Step>>,
}

impl Boundary {
    /// The faces of the solid, bounded by the arcs that have fins on them.
    pub(super) fn bounded(&self, arcs: &Arcs) -> Vec<Face> {
        let mut sides = Vec::new();
        arcs.arcs.iter().flat_map(|arc| &arc.fins).for_each(|fin| {
            if !sides.contains(&(fin.surface, fin.flipped)) {
                sides.push((fin.surface, fin.flipped))
            }
        });
        let mut faces = sides
            .into_iter()
            .flat_map(|(surface, flipped)| {
                let loops = self.walk(arcs, surface, flipped);
                self.group(arcs, surface, flipped, loops)
                    .into_iter()
                    .map(move |loops| Face {
                        surface,
                        flipped,
                        loops,
                    })
            })
            .collect::<Vec<_>>();
        faces.extend(self.whole(arcs));
        faces
    }
    /// The faces that are all of a surface, which only a sphere without edges can be.
    fn whole(&self, arcs: &Arcs) -> Vec<Face> {
        self.surfaces
            .iter()
            .enumerate()
            .filter(|&(index, _)| {
                arcs.arcs
                    .iter()
                    .all(|arc| arc.fins.iter().all(|fin| fin.surface != index))
            })
            .filter_map(|(index, surface)| {
                let Surface::Sphere { center, radius } = surface else {
                    return None;
                };
                let count = 2 * self.surfaces.len() + 1;
                let point = (0..count)
                    .map(|step| center + spread(step, count) * *radius)
                    .find(|point| self.through(point) == [index])?;
                let sign = self.face(&point, index)?;
                Some(Face {
                    surface: index,
                    flipped: sign < 0.0,
                    loops: Vec::new(),
                })
            })
            .collect()
    }
    /// The closed walks along the arcs that have a fin on the side of the surface.
    fn walk(&self, arcs: &Arcs, surface: usize, flipped: bool) -> Vec<Vec<Step>> {
        let steps = arcs
            .arcs
            .iter()
            .enumerate()
            .flat_map(|(index, arc)| {
                arc.fins
                    .iter()
                    .filter(|fin| fin.surface == surface && fin.flipped == flipped)
                    .map(move |fin| (index, fin.forward))
            })
            .collect::<Vec<_>>();
        let ends = |(index, forward): Step| {
            arcs.arcs[index]
                .ends
                .map(|[start, end]| if forward { [start, end] } else { [end, start] })
        };
        let sign = if flipped { -1.0 } else { 1.0 };
        let mut walked = vec![false; steps.len()];
        let mut loops = Vec::new();
        (0..steps.len()).for_each(|first| {
            let mut found = Vec::new();
            let mut next = Some(first);
            while let Some(step) = next.filter(|&step| !walked[step]) {
                walked[step] = true;
                found.push(steps[step]);
                next = ends(steps[step]).and_then(|[_, vertex]| {
                    let point = &arcs.vertices[vertex];
                    let normal = self.surfaces[surface].normal(point) * sign;
                    let [a, b] = frame(&normal);
                    let angle = |(index, forward): Step, leaving: bool| {
                        let toward = &self.beside(arcs, index, forward == leaving) - point;
                        (&toward * &b).value().atan2((&toward * &a).value())
                    };
                    let back = angle(steps[step], false);
                    (0..steps.len())
                        .filter(|&other| ends(steps[other]).is_some_and(|[from, _]| from == vertex))
                        .min_by(|&one, &two| {
                            let turn = |other: usize| {
                                let (index, forward) = steps[other];
                                if (index, !forward) == steps[step] {
                                    TAU
                                } else {
                                    (back - angle(steps[other], true)).rem_euclid(TAU)
                                }
                            };
                            turn(one).total_cmp(&turn(two))
                        })
                });
            }
            if !found.is_empty() {
                loops.push(found)
            }
        });
        loops
    }
    /// The point of an arc a short way from its start, or from its end.
    fn beside(&self, arcs: &Arcs, index: usize, start: bool) -> Coordinate<3> {
        let arc = &arcs.arcs[index];
        let length = arc
            .samples
            .windows(2)
            .map(|pair| (&pair[1] - &pair[0]).norm().value())
            .sum::<Scalar>();
        let along = (self.size.value() * NEAR / length).min(0.25);
        arcs.point(arc, if start { along } else { 1.0 - along })
    }
    /// The loops of each face, an outer one first where the face has one once flattened.
    fn group(
        &self,
        arcs: &Arcs,
        surface: usize,
        flipped: bool,
        loops: Vec<Vec<Step>>,
    ) -> Vec<Vec<Vec<Step>>> {
        let places = loops
            .iter()
            .map(|steps| {
                steps
                    .iter()
                    .flat_map(|&(index, forward)| {
                        (0..PARTS).map(move |part| {
                            let fraction = part as Scalar / PARTS as Scalar;
                            let fraction = if forward { fraction } else { 1.0 - fraction };
                            arcs.point(&arcs.arcs[index], fraction)
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let flat = flatten(&self.surfaces[surface], &places);
        let sign = if flipped { -1.0 } else { 1.0 };
        let areas = flat
            .iter()
            .zip(&loops)
            .map(|(polygon, steps)| {
                let slit = steps
                    .iter()
                    .all(|&(index, forward)| steps.contains(&(index, !forward)));
                if slit { 0.0 } else { sign * area(polygon) }
            })
            .collect::<Vec<_>>();
        let mut faces = (0..loops.len())
            .filter(|&outer| areas[outer] > 0.0)
            .map(|outer| vec![outer])
            .collect::<Vec<_>>();
        let mut around = Vec::new();
        (0..loops.len())
            .filter(|&hole| areas[hole] <= 0.0)
            .for_each(|hole| {
                let point = flat[hole][PARTS / 2];
                match faces
                    .iter_mut()
                    .filter(|face| within(&flat[face[0]], point))
                    .min_by(|one, two| areas[one[0]].total_cmp(&areas[two[0]]))
                {
                    Some(face) => face.push(hole),
                    None => around.push(hole),
                }
            });
        if !around.is_empty() {
            faces.push(around)
        }
        faces
            .into_iter()
            .map(|face| face.into_iter().map(|index| loops[index].clone()).collect())
            .collect()
    }
}

/// The direction at a step of a spiral that spreads a count of them over all directions.
fn spread(step: usize, count: usize) -> Direction<3> {
    let height = 1.0 - (2 * step + 1) as Scalar / count as Scalar;
    let level = (1.0 - height * height).sqrt();
    let angle = Angle::radians(TAU * 0.618_033_988_749_895 * step as Scalar);
    Direction::const_from([
        level * angle.cos().value(),
        level * angle.sin().value(),
        height,
    ])
}

/// The loops of a surface in a plane, without tearing it and keeping which way is around.
fn flatten(surface: &Surface, loops: &[Vec<Coordinate<3>>]) -> Vec<Vec<[Scalar; 2]>> {
    match surface {
        Surface::Plane { normal, .. } => {
            let [a, b] = frame(normal);
            mapped(loops, |place| [(place * &a).value(), (place * &b).value()])
        }
        Surface::Cylinder { point, axis, .. } => {
            let [a, b] = frame(axis);
            let along = |place: &Coordinate<3>| ((place - point) * axis).value();
            let (low, high) = loops
                .iter()
                .flatten()
                .map(along)
                .fold((Scalar::MAX, Scalar::MIN), |(low, high), z| {
                    (low.min(z), high.max(z))
                });
            let span = (high - low).max(Scalar::MIN_POSITIVE);
            mapped(loops, |place| {
                let offset = place - point;
                let (x, y) = ((&offset * &a).value(), (&offset * &b).value());
                let ring = (1.0 + (high - along(place)) / span) / x.hypot(y);
                [ring * x, ring * y]
            })
        }
        Surface::Sphere { center, radius } => {
            let units = loops
                .iter()
                .flatten()
                .map(|place| (place - center) / *radius)
                .collect::<Vec<_>>();
            let pole = (0..27)
                .filter(|&index| index != 13)
                .map(|index| {
                    Coordinate::from(
                        [index / 9, index / 3 % 3, index % 3].map(|i| i as Scalar - 1.0),
                    )
                    .normalized()
                })
                .min_by(|one, two| {
                    let nearest = |pole: &Direction<3>| {
                        units
                            .iter()
                            .map(|unit| (unit * pole).value())
                            .fold(-1.0, Scalar::max)
                    };
                    nearest(one).total_cmp(&nearest(two))
                })
                .expect("a direction");
            let [a, b] = frame(&pole);
            mapped(loops, |place| {
                let unit = (place - center) / *radius;
                let stretch = 1.0 / (1.0 - (&unit * &pole).value());
                [
                    (&unit * &b).value() * stretch,
                    (&unit * &a).value() * stretch,
                ]
            })
        }
    }
}

/// Every place of every loop, as the map takes it into the plane.
fn mapped(
    loops: &[Vec<Coordinate<3>>],
    map: impl Fn(&Coordinate<3>) -> [Scalar; 2],
) -> Vec<Vec<[Scalar; 2]>> {
    loops
        .iter()
        .map(|places| places.iter().map(&map).collect())
        .collect()
}

/// The area that a polygon goes around, negative where it goes clockwise.
fn area(polygon: &[[Scalar; 2]]) -> Scalar {
    let origin = polygon[0];
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(a, b)| {
            let [a, b] = [a, b].map(|p| [p[0] - origin[0], p[1] - origin[1]]);
            0.5 * (a[0] * b[1] - a[1] * b[0])
        })
        .sum()
}

/// Whether a point is within a polygon.
fn within(polygon: &[[Scalar; 2]], [x, y]: [Scalar; 2]) -> bool {
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .filter(|&(a, b)| {
            (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
        })
        .count()
        % 2
        == 1
}
