use super::{Arc, Arcs, Curve, SAMPLES, at, cut::least};
use crate::{
    geometry::Coordinate,
    math::{Quantity, Scalar, Tensor},
    units::Length,
};

impl Arcs {
    /// The nearest point to the point of any arc, if one is nearer than the distance.
    pub(in crate::geometry::csg::boundary) fn nearest(
        &self,
        point: &Coordinate<3>,
        mut distance: Quantity<Length>,
    ) -> Option<Coordinate<3>> {
        let mut nearest = None;
        self.arcs.iter().for_each(|arc| {
            self.minima(arc, point, distance)
                .into_iter()
                .for_each(|candidate| {
                    let away = (&candidate - point).norm();
                    if away < distance {
                        distance = away;
                        nearest = Some(candidate);
                    }
                })
        });
        nearest
    }
    /// The points of an arc that are nearer to the point than those about them, which may be
    /// left out where the arc cannot come within the distance.
    fn minima(
        &self,
        arc: &Arc,
        point: &Coordinate<3>,
        distance: Quantity<Length>,
    ) -> Vec<Coordinate<3>> {
        match &self.curves[arc.curve] {
            Curve::Line(line) => {
                let along = ((point - &line.point) * &line.direction).value();
                vec![line.point(Quantity::new(along.clamp(arc.from, arc.to)))]
            }
            curve @ Curve::Loop(_) => {
                let distances = arc
                    .samples
                    .iter()
                    .map(|sample| (sample - point).norm())
                    .collect::<Vec<_>>();
                let near = |index: usize| distances[index] - arc.spacing < distance;
                let away = |parameter: Scalar| (at(curve, parameter) - point).norm().value();
                let step = (arc.to - arc.from) / SAMPLES as Scalar;
                (0..=SAMPLES)
                    .filter(|&index| {
                        near(index)
                            && (index == 0 || distances[index] < distances[index - 1])
                            && (index == SAMPLES || distances[index] <= distances[index + 1])
                    })
                    .flat_map(|index| {
                        let parameter = arc.from + step * index as Scalar;
                        let low = (parameter - step).max(arc.from);
                        let high = (parameter + step).min(arc.to);
                        [
                            arc.samples[index].clone(),
                            at(curve, least(away, low, high)),
                        ]
                    })
                    .collect()
            }
        }
    }
}
