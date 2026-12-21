mod contraction;
mod elastic;
mod elastic_hyperviscous;
mod hyperelastic;
mod hyperviscoelastic;
mod viscoelastic;

use crate::math::Tensor;
use crate::{
    domain::item::solid::SolidItem,
    fem::element::{
        ElementNodalCoordinates, ElementNodalVelocities,
        surface::{SurfaceElement, SurfaceFiniteElement},
    },
    mechanics::{
        DeformationGradient, DeformationGradientList, DeformationGradientRate,
        DeformationGradientRateList,
    },
};

impl<const G: usize, const N: usize, const O: usize> SolidItem for SurfaceElement<G, N, O>
where
    Self: SurfaceFiniteElement<G, N, N>,
{
    type Coordinates = ElementNodalCoordinates<N>;
    type Velocities = ElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        self.gradient_vectors()
            .iter()
            .zip(
                Self::normals(nodal_coordinates)
                    .into_iter()
                    .zip(self.reference_normals()),
            )
            .map(|(gradient_vectors, normal_and_reference_normal)| {
                nodal_coordinates
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_coordinate, gradient_vector)| {
                        DeformationGradient::from((nodal_coordinate, gradient_vector))
                    })
                    .sum::<DeformationGradient>()
                    + DeformationGradient::from(normal_and_reference_normal)
            })
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        self.gradient_vectors()
            .iter()
            .zip(
                Self::normal_rates(nodal_coordinates, nodal_velocities)
                    .into_iter()
                    .zip(self.reference_normals()),
            )
            .map(|(gradient_vectors, normal_rate_and_reference_normal)| {
                nodal_velocities
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_velocity, gradient_vector)| {
                        DeformationGradientRate::from((nodal_velocity, gradient_vector))
                    })
                    .sum::<DeformationGradientRate>()
                    + DeformationGradientRate::from(normal_rate_and_reference_normal)
            })
            .collect()
    }
}
