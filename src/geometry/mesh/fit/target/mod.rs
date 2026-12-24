#[cfg(test)]
mod test;

use super::{Target, oracle::TessellationOracle};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        csg::Sphere,
        mesh::Watertight,
        oracle::{Projection, SurfaceOracle},
    },
    math::{Quantity, Scalar, Tensor},
};
use std::thread::scope;

/// What a mesh can be fitted to.
pub trait FitTarget {
    /// What answers for the surface while a mesh is fitted to it.
    fn oracle(&self) -> impl SurfaceOracle + Sync + '_;
}

impl FitTarget for Watertight {
    fn oracle(&self) -> impl SurfaceOracle + Sync + '_ {
        TessellationOracle::new(self)
    }
}

impl FitTarget for Sphere {
    fn oracle(&self) -> impl SurfaceOracle + Sync + '_ {
        self
    }
}

const TIE_TOLERANCE: Scalar = 1.0e-6;

/// The target of each face on the surface that owns it, and how far the face is from its plane.
pub(super) fn targets<S>(
    oracles: &[&S],
    owners: &[usize],
    faces: &[Vec<usize>],
    coordinates: &Coordinates<3>,
    chunk: usize,
) -> Result<Vec<Target>, &'static str>
where
    S: SurfaceOracle + Sync,
{
    let mut targets = vec![None; faces.len()];
    scope(|scope| {
        targets
            .chunks_mut(chunk)
            .zip(faces.chunks(chunk))
            .zip(owners.chunks(chunk))
            .for_each(|((targets, faces), owners)| {
                scope.spawn(move || {
                    targets.iter_mut().zip(faces).zip(owners).for_each(
                        |((target, face), &owner)| {
                            let centroid = face
                                .iter()
                                .map(|&node| &coordinates[node])
                                .sum::<Coordinate<_>>()
                                / face.len() as Scalar;
                            let tolerance = face
                                .iter()
                                .map(|&node| (&coordinates[node] - &centroid).norm())
                                .sum::<Quantity<_>>()
                                / face.len() as Scalar
                                * TIE_TOLERANCE;
                            *target = oracles[owner].project_tied(&centroid, tolerance).map(
                                |Projection { point, normal, .. }| {
                                    let distance = face
                                        .iter()
                                        .map(|&node| {
                                            let deviation = (&coordinates[node] - &point) * &normal;
                                            deviation * deviation
                                        })
                                        .fold(Quantity::default(), Quantity::max);
                                    (point, normal, distance)
                                },
                            );
                        },
                    )
                });
            });
    });
    targets
        .into_iter()
        .collect::<Option<_>>()
        .ok_or("the surface has no nearest point")
}
