#[cfg(test)]
mod test;

use super::{Arc, Boundary, TOLERANCE, cut::SAME};
use crate::{
    geometry::Coordinate,
    math::{CrossProduct, Quantity, Scalar, Tensor},
    units::Length,
};

/// How many times a vertex is moved toward where its surfaces cross.
const STEPS: usize = 4;

impl Boundary {
    /// Gives each arc with ends the vertices at them, and returns the vertices, where ends that are
    /// at one place are one vertex.
    pub(super) fn join(&self, arcs: &mut [Arc]) -> Vec<Coordinate<3>> {
        let near = self.scale() * SAME;
        let mut found = Vec::<Vec<_>>::new();
        arcs.iter_mut().for_each(|Arc { ends, samples, .. }| {
            let Some(ends) = ends else { return };
            *ends = [0, samples.len() - 1].map(|sample| {
                let end = &samples[sample];
                if let Some(index) = found
                    .iter()
                    .position(|ends| (&ends[0] - end).norm() <= near)
                {
                    found[index].push(end.clone());
                    index
                } else {
                    found.push(vec![end.clone()]);
                    found.len() - 1
                }
            })
        });
        found
            .into_iter()
            .map(|ends| {
                let middle = ends.iter().sum::<Coordinate<_>>() / ends.len() as Scalar;
                self.corner(middle, near)
            })
            .collect()
    }
    /// Where the three surfaces within the distance of the point that cross most cleanly do so, or
    /// the point if no three of them cross.
    fn corner(&self, mut point: Coordinate<3>, near: Quantity<Length>) -> Coordinate<3> {
        let through = self
            .surfaces
            .iter()
            .filter(|surface| surface.distance(&point).abs() <= near)
            .collect::<Vec<_>>();
        let normals = through
            .iter()
            .map(|surface| surface.normal(&point))
            .collect::<Vec<_>>();
        let volume = |[a, b, c]: [usize; _]| (&normals[a] * normals[b].cross(&normals[c])).abs();
        let count = through.len();
        let cleanest = (0..count)
            .flat_map(|a| (a + 1..count).flat_map(move |b| (b + 1..count).map(move |c| [a, b, c])))
            .max_by(|&a, &b| volume(a).value().total_cmp(&volume(b).value()));
        let Some(three) = cleanest.filter(|&three| volume(three).value() > TOLERANCE.sqrt()) else {
            return point;
        };
        let [first, second, third] = three.map(|index| through[index]);
        for _ in 0..STEPS {
            let [a, b, c] = [first, second, third].map(|surface| surface.normal(&point));
            let away = b.cross(&c) * first.distance(&point)
                + c.cross(&a) * second.distance(&point)
                + a.cross(&b) * third.distance(&point);
            point -= away / (a * b.cross(c));
        }
        point
    }
}
