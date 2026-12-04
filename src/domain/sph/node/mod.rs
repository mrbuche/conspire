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

type Offset = TensorRank1<3, Reference, Dimensionless>;
type Correction = TensorRank2<3, Reference, Reference, Dimensionless>;

impl Node {
    /// The nodes of the particles, bonded to the particles within the support radius, with the
    /// kernel gradient vectors in the reference configuration.
    ///
    /// The gradient vector of the bond from particle $i$ to its neighbor $j$ is
    ///
    /// $$\boldsymbol{g}_{ij}=V_j\,\boldsymbol{L}_i\,\nabla W(\boldsymbol{X}_j-\boldsymbol{X}_i),\qquad
    /// \boldsymbol{L}_i=\Big[\sum_j V_j\,\nabla W(\boldsymbol{X}_j-\boldsymbol{X}_i)\otimes(\boldsymbol{X}_j-\boldsymbol{X}_i)\Big]^{-1},$$
    ///
    /// where the correction $\boldsymbol{L}_i$ makes a linear field exact, so that
    /// $\sum_j\boldsymbol{g}_{ij}\otimes\boldsymbol{X}_j=\boldsymbol{I}$. The bond of a particle
    /// to itself is $-\sum_{j\ne i}\boldsymbol{g}_{ij}$, and comes last, so that a constant field
    /// has no gradient.
    ///
    /// The neighbors are found once, here, and stay what they are as the particles move.
    pub(crate) fn vec_from_particles(
        reference_coordinates: &[ReferenceCoordinate],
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
        reference_coordinates: &[ReferenceCoordinate],
        volumes: &[Quantity<Volume>],
        radius: Quantity<Length>,
        kernel: Kernel,
    ) -> Result<Self, ParticleError> {
        let weighted_offsets = others
            .iter()
            .map(|&other| {
                let offset: Offset =
                    (&reference_coordinates[other] - &reference_coordinates[particle]) / radius;
                let distance = offset.norm().value();
                let weight = if distance > 0.0 {
                    volumes[other] / (radius * radius * radius)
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
        let self_gradient_vector = -gradient_vectors.iter().sum::<BondGradientVector>();
        neighbors.push(particle);
        gradient_vectors.push(self_gradient_vector);
        Ok(Self::new(volumes[particle], neighbors, gradient_vectors))
    }
}
