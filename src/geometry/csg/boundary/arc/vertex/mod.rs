#[cfg(test)]
mod test;

use super::{super::curve::Curve, Arc, Boundary, TOLERANCE, cut::SAME};
use crate::{
    geometry::Coordinate,
    math::{CrossProduct, Scalar, Tensor},
};
use core::f64::consts::TAU;

/// How many times a vertex is moved toward where its surfaces cross.
const STEPS: usize = 4;

impl Boundary {
    /// Gives each arc with ends the vertices at them, and returns the vertices, where ends that are
    /// at one place are one vertex.
    pub(super) fn join(&self, arcs: &mut [Arc]) -> Vec<Coordinate<3>> {
        let near = self.size * SAME;
        let mut found = Vec::<(Vec<_>, Vec<_>)>::new();
        arcs.iter_mut().for_each(
            |Arc {
                 ends,
                 fins,
                 samples,
                 ..
             }| {
                let Some(ends) = ends else { return };
                *ends = [0, samples.len() - 1].map(|sample| {
                    let end = &samples[sample];
                    let index = found
                        .iter()
                        .position(|(ends, _)| (&ends[0] - end).norm() <= near)
                        .unwrap_or_else(|| {
                            found.push((Vec::new(), Vec::new()));
                            found.len() - 1
                        });
                    let (ends, surfaces) = &mut found[index];
                    ends.push(end.clone());
                    fins.iter().for_each(|fin| {
                        if !surfaces.contains(&fin.surface) {
                            surfaces.push(fin.surface)
                        }
                    });
                    index
                })
            },
        );
        found
            .into_iter()
            .map(|(ends, surfaces)| {
                let middle = ends.iter().sum::<Coordinate<_>>() / ends.len() as Scalar;
                self.corner(middle, &surfaces)
            })
            .collect()
    }
    /// Where the three of the surfaces that cross most cleanly do so, or the point if no three of
    /// them cross.
    fn corner(&self, mut point: Coordinate<3>, surfaces: &[usize]) -> Coordinate<3> {
        let through = surfaces
            .iter()
            .map(|&surface| &self.surfaces[surface])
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

/// Makes one of the two arcs that meet where nothing else does, if they are of one curve and do
/// the same across it, and drops the vertices that are then within an edge. A loop left with only
/// such a vertex is a whole one, with none.
pub(super) fn merge(curves: &[Curve], arcs: &mut Vec<Arc>, vertices: &mut Vec<Coordinate<3>>) {
    let mut degrees = vec![0; vertices.len()];
    arcs.iter()
        .filter_map(|arc| arc.ends)
        .flatten()
        .for_each(|vertex| degrees[vertex] += 1);
    let at = |arcs: &[Arc], end: usize, vertex| {
        arcs.iter()
            .position(|arc| arc.ends.is_some_and(|ends| ends[end] == vertex))
    };
    degrees
        .into_iter()
        .enumerate()
        .filter(|&(_, degree)| degree == 2)
        .for_each(|(vertex, _)| {
            let (Some(before), Some(after)) = (at(arcs, 1, vertex), at(arcs, 0, vertex)) else {
                return;
            };
            let (first, second) = (&arcs[before], &arcs[after]);
            if before == after {
                arcs[before].ends = None;
            } else if first.curve == second.curve
                && first.edge == second.edge
                && first.fins.len() == second.fins.len()
                && first.fins.iter().all(|fin| second.fins.contains(fin))
            {
                let curve = &curves[first.curve];
                let turns = match curve {
                    Curve::Line(_) => 0.0,
                    Curve::Loop(_) => TAU * ((first.to - second.from) / TAU).round(),
                };
                let [start, _] = first.ends.expect("an arc that ends at a vertex");
                let [_, end] = second.ends.expect("an arc that starts at a vertex");
                let mut whole = Arc::new(
                    curve,
                    first.curve,
                    [first.from, second.to + turns],
                    (first.edge, first.fins.clone()),
                );
                whole.ends = (start != vertex || end != vertex).then_some([start, end]);
                arcs[before] = whole;
                arcs.remove(after);
            }
        });
    let mut kept = vec![None; vertices.len()];
    let mut found = Vec::new();
    arcs.iter_mut()
        .filter_map(|arc| arc.ends.as_mut())
        .flatten()
        .for_each(|vertex| {
            *vertex = *kept[*vertex].get_or_insert_with(|| {
                found.push(vertices[*vertex].clone());
                found.len() - 1
            })
        });
    *vertices = found;
}
