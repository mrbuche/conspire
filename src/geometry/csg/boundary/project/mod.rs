#[cfg(test)]
mod test;

use super::Boundary;
use crate::{
    geometry::{
        Coordinate, Direction,
        oracle::{Projection, SolidOracle, SurfaceOracle, ToSurfaceOracle},
    },
    math::{Quantity, Tensor},
    units::{Length, ReciprocalLength},
};

impl Boundary {
    /// The unit normal out of the solid at a point of the boundary, from the faces at it.
    fn outward(&self, point: &Coordinate<3>) -> Direction<3> {
        let faces = self.faces_at(point);
        let mut sum = Direction::default();
        faces
            .iter()
            .for_each(|&(index, sign)| sum += self.surfaces[index].normal(point) * sign);
        if sum.norm().value() > 0.5 {
            sum.normalized()
        } else {
            faces.first().map_or_else(
                || Direction::const_from([1.0, 0.0, 0.0]),
                |&(index, sign)| self.surfaces[index].normal(point) * sign,
            )
        }
    }
}

impl SurfaceOracle for Boundary {
    /// The nearest point of the boundary, which is on a surface where that is nearest to the
    /// point, or else on an arc.
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        let mut distance = Quantity::new(f64::INFINITY);
        let mut nearest = None;
        self.surfaces.iter().for_each(|surface| {
            let foot = surface.foot(point, self.tolerance);
            let away = (&foot - point).norm();
            if away < distance && self.on_boundary(&foot) {
                distance = away;
                nearest = Some(foot);
            }
        });
        let nearest = self.arcs.nearest(point, distance).or(nearest)?;
        let away = point - &nearest;
        let normal = if away.norm() <= self.tolerance {
            self.outward(&nearest)
        } else if self.contains(point) {
            away.normalized() * -1.0
        } else {
            away.normalized()
        };
        Some(Projection {
            point: nearest,
            normal,
            exact: true,
        })
    }
}

impl SolidOracle for Boundary {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.project(point).map_or_else(
            || {
                let distance = Quantity::new(f64::INFINITY);
                if self.contains(point) {
                    distance * -1.0
                } else {
                    distance
                }
            },
            |projection| {
                let offset = point - &projection.point;
                let distance = offset.norm();
                if (&offset * &projection.normal) < Quantity::default() {
                    distance * -1.0
                } else {
                    distance
                }
            },
        )
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.contains(point)
    }
    /// The greatest curvature of the surfaces that have a face at the point of the boundary
    /// nearest to it.
    fn curvature(&self, point: &Coordinate<3>) -> Option<Quantity<ReciprocalLength>> {
        let nearest = self.project(point)?.point;
        self.faces_at(&nearest)
            .into_iter()
            .map(|(index, _)| self.surfaces[index].curvature())
            .reduce(Quantity::max)
    }
}

impl ToSurfaceOracle for Boundary {
    fn to_surface_oracle(&self) -> impl SurfaceOracle + Sync + '_ {
        self
    }
}
