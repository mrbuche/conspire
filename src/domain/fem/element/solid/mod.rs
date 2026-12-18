pub mod elastic;
pub mod elastic_hyperviscous;
pub mod elastic_plastic;
pub mod elastic_viscoplastic;
pub mod hyperelastic;
pub mod hyperelastic_plastic;
pub mod hyperelastic_viscoplastic;
pub mod hyperviscoelastic;
pub mod mass;
pub mod viscoelastic;
mod volume;

use crate::{
    fem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, FiniteElement, GradientVectors,
        stabilized::StabilizedElement,
        surface::{SurfaceElement, SurfaceFiniteElement},
    },
    math::{Current, Tensor, TensorRank1List, TensorRank2},
    mechanics::{
        DampingList2D, DeformationGradient, DeformationGradientList, DeformationGradientRate,
        DeformationGradientRateList, ForceList, StiffnessList2D,
    },
    units::{Length, Velocity},
};

use crate::domain::item::solid::{
    SolidItem,
    embed::{deformation_gradient, deformation_gradient_rate},
};

pub type ElementNodalForcesSolid<const N: usize> = ForceList<N>;
pub type ElementNodalStiffnessesSolid<const N: usize> = StiffnessList2D<N>;
pub type ElementNodalDampingsSolid<const N: usize> = DampingList2D<N>;

pub trait SolidFiniteElement<const G: usize, const M: usize, const N: usize, const P: usize>
where
    Self: FiniteElement<G, M, N, P>
        + SolidItem<
            Coordinates = ElementNodalCoordinates<N>,
            Velocities = ElementNodalVelocities<N>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
}

impl<T, const G: usize, const M: usize, const N: usize, const P: usize>
    SolidFiniteElement<G, M, N, P> for T
where
    T: FiniteElement<G, M, N, P>
        + SolidItem<
            Coordinates = ElementNodalCoordinates<N>,
            Velocities = ElementNodalVelocities<N>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
}

impl<const G: usize, const N: usize, const O: usize> SolidItem for Element<3, G, N, O> {
    type Coordinates = ElementNodalCoordinates<N>;
    type Velocities = ElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        deformation_gradients(self.gradient_vectors(), nodal_coordinates)
    }
    fn deformation_gradient_rates(
        &self,
        _: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        deformation_gradient_rates(self.gradient_vectors(), nodal_velocities)
    }
}

/// The deformation gradients, in three dimensions, of an element in the first `D` dimensions.
pub(crate) fn deformation_gradients<const D: usize, const G: usize, const N: usize>(
    gradient_vectors: &GradientVectors<D, G, N>,
    nodal_coordinates: &TensorRank1List<D, Current, N, Length>,
) -> DeformationGradientList<G> {
    gradient_vectors
        .iter()
        .map(|gradient_vectors| {
            deformation_gradient(
                &nodal_coordinates
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_coordinate, gradient_vector)| {
                        TensorRank2::from((nodal_coordinate, gradient_vector))
                    })
                    .sum(),
            )
        })
        .collect()
}

/// The deformation gradient rates, in three dimensions, of an element in the first `D` dimensions.
pub(crate) fn deformation_gradient_rates<const D: usize, const G: usize, const N: usize>(
    gradient_vectors: &GradientVectors<D, G, N>,
    nodal_velocities: &TensorRank1List<D, Current, N, Velocity>,
) -> DeformationGradientRateList<G> {
    gradient_vectors
        .iter()
        .map(|gradient_vectors| {
            deformation_gradient_rate(
                &nodal_velocities
                    .iter()
                    .zip(gradient_vectors)
                    .map(|(nodal_velocity, gradient_vector)| {
                        TensorRank2::from((nodal_velocity, gradient_vector))
                    })
                    .sum(),
            )
        })
        .collect()
}

impl<const N: usize> SolidItem for StabilizedElement<N> {
    type Coordinates = ElementNodalCoordinates<N>;
    type Velocities = ElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<1>;
    type DeformationGradientRates = DeformationGradientRateList<1>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> DeformationGradientList<1> {
        deformation_gradients(self.gradient_vectors(), nodal_coordinates)
    }
    fn deformation_gradient_rates(
        &self,
        _: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<1> {
        deformation_gradient_rates(self.gradient_vectors(), nodal_velocities)
    }
}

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
                    .iter()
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
                    .iter()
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
