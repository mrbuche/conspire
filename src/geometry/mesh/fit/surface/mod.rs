#[cfg(test)]
mod test;

use super::Target;
use crate::{
    geometry::{Coordinate, Coordinates, Direction},
    math::{Quantity, Scalar, Tensor},
    units::Length,
};
use std::thread::scope;

const TIE_TOLERANCE: Scalar = 1.0e-6;

/// What the fitting asks of a surface.
pub(crate) trait SurfaceOracle: Sync {
    /// The point of the surface that a face with this centroid is drawn to, and the normal there.
    /// Points within the tolerance of being as near as each other are all nearest.
    fn target(
        &self,
        centroid: &Coordinate<3>,
        tolerance: Quantity<Length>,
    ) -> Option<(Coordinate<3>, Direction<3>)>;
    /// The nearest point of the surface.
    fn project(&self, point: &Coordinate<3>) -> Option<Coordinate<3>>;
}

/// The target of each face on the surface that owns it, and how far the face is from its plane.
pub(super) fn targets<S>(
    oracles: &[&S],
    owners: &[usize],
    faces: &[Vec<usize>],
    coordinates: &Coordinates<3>,
    chunk: usize,
) -> Result<Vec<Target>, &'static str>
where
    S: SurfaceOracle,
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
                            *target = oracles[owner].target(&centroid, tolerance).map(
                                |(point, normal)| {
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
