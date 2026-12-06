#[cfg(test)]
mod test;

use crate::{
    domain::{
        nodal::node::{BondGradientVector, Node},
        sph::{Kernel, ParticleError, search::neighbors},
    },
    math::{Quantity, Reference, Scalar, Tensor, TensorArray, TensorRank1, TensorRank2},
    mechanics::ReferenceCoordinate,
    units::{Dimensionless, Length, Volume},
};

const SINGULAR: Scalar = 1e-8;

type Offset<const D: usize> = TensorRank1<D, Reference, Dimensionless>;
type Correction<const D: usize> = TensorRank2<D, Reference, Reference, Dimensionless>;

impl<const D: usize> Node<D> {
    pub(crate) fn vec_from_particles(
        reference_coordinates: &[ReferenceCoordinate<D>],
        volumes: &[Quantity<Volume>],
        radius: Quantity<Length>,
        kernel: Kernel,
    ) -> Result<Vec<Self>, ParticleError> {
        if reference_coordinates.len() != volumes.len() {
            return Err(ParticleError::Lengths {
                coordinates: reference_coordinates.len(),
                volumes: volumes.len(),
            });
        }
        if radius.is_nan() || radius <= Quantity::zero() {
            return Err(ParticleError::Radius);
        }
        if let Some(particle) = volumes
            .iter()
            .position(|&volume| volume.is_nan() || volume <= Quantity::zero())
        {
            return Err(ParticleError::Volume(particle));
        }
        neighbors(reference_coordinates, radius)
            .into_iter()
            .enumerate()
            .map(|(particle, others)| {
                Self::from_neighbors(
                    particle,
                    others,
                    reference_coordinates,
                    volumes,
                    radius,
                    kernel,
                )
            })
            .collect()
    }
    fn from_neighbors(
        particle: usize,
        others: Vec<usize>,
        reference_coordinates: &[ReferenceCoordinate<D>],
        volumes: &[Quantity<Volume>],
        radius: Quantity<Length>,
        kernel: Kernel,
    ) -> Result<Self, ParticleError> {
        let weighted_offsets = others
            .iter()
            .map(|&other| {
                let offset: Offset<D> =
                    (&reference_coordinates[other] - &reference_coordinates[particle]) / radius;
                let distance = offset.norm().value();
                let weight: Quantity = if distance > 0.0 {
                    Quantity::new(volumes[other].value() / radius.value().powi(D as i32))
                        * (kernel.derivative(distance) / distance)
                } else {
                    Quantity::zero()
                };
                (weight, offset)
            })
            .collect::<Vec<_>>();
        let mut correction = Correction::zero();
        weighted_offsets
            .iter()
            .for_each(|(weight, offset)| correction += Correction::from((offset, offset)) * weight);
        let determinant = correction.determinant();
        if determinant.is_nan() || determinant.abs() < SINGULAR {
            return Err(ParticleError::Singular(particle));
        }
        let inverse = correction.inverse();
        let mut neighbors = others;
        let mut gradient_vectors = weighted_offsets
            .iter()
            .map(|(weight, offset)| (&inverse * offset) * weight / radius)
            .collect::<Vec<_>>();
        let self_gradient_vector = -gradient_vectors.iter().sum::<BondGradientVector<D>>();
        neighbors.push(particle);
        gradient_vectors.push(self_gradient_vector);
        Ok(Self::new(volumes[particle], neighbors, gradient_vectors))
    }
}
