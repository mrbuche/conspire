mod quadrilateral;
mod triangle;

pub use self::{quadrilateral::Quadrilateral, triangle::Triangle};

use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, elastic::Elastic, hyperelastic::Hyperelastic},
    },
    domain::{
        error::element::AtPoints,
        item::solid::{
            SolidItem,
            elastic::ElasticItem,
            hyperelastic::HyperelasticItem,
            plane::{deformation_gradient, deformation_gradient_rate, force, stiffness},
        },
    },
    fem::element::{
        Element, FiniteElement, FiniteElementError, IntegrationWeights, ParametricCoordinate,
        ParametricCoordinates, ParametricReference, Recomputed, ShapeFunctions,
        ShapeFunctionsGradients, surface::SurfaceElement,
    },
    math::{
        Current, Quantity, Reference, ScalarList, Tensor, TensorRank1List, TensorRank2,
        TensorRank2List2D,
    },
    mechanics::{
        DeformationGradientList, DeformationGradientRateList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
    units::{Energy, Force, ForcePerLength, Length, Velocity, Volume},
};

const M: usize = 2;

pub type PlanarElementNodalCoordinates<const N: usize> = TensorRank1List<M, Current, N, Length>;
pub type PlanarElementNodalVelocities<const N: usize> = TensorRank1List<M, Current, N, Velocity>;
pub type PlanarElementNodalReferenceCoordinates<const N: usize> =
    TensorRank1List<M, Reference, N, Length>;
pub type PlanarElementNodalForcesSolid<const N: usize> = TensorRank1List<M, Current, N, Force>;
pub type PlanarElementNodalStiffnessesSolid<const N: usize> =
    TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>;

impl<const G: usize, const N: usize, const O: usize, const P: usize> FiniteElement<G, M, N, P>
    for Element<2, G, N, O>
where
    SurfaceElement<G, N, O>: FiniteElement<G, M, N, P>,
{
    fn integration_points() -> ParametricCoordinates<G, M> {
        SurfaceElement::<G, N, O>::integration_points()
    }
    fn integration_weights(&self) -> &IntegrationWeights<G, Volume> {
        &self.integration_weights
    }
    fn parametric_reference() -> ParametricReference<M, N> {
        SurfaceElement::<G, N, O>::parametric_reference()
    }
    fn parametric_weights() -> ScalarList<G> {
        SurfaceElement::<G, N, O>::parametric_weights()
    }
    fn shape_functions(parametric_coordinate: ParametricCoordinate<M>) -> ShapeFunctions<P> {
        SurfaceElement::<G, N, O>::shape_functions(parametric_coordinate)
    }
    fn shape_functions_gradients(
        parametric_coordinate: ParametricCoordinate<M>,
    ) -> ShapeFunctionsGradients<M, P> {
        SurfaceElement::<G, N, O>::shape_functions_gradients(parametric_coordinate)
    }
}

impl<const G: usize, const N: usize, const O: usize>
    From<(PlanarElementNodalReferenceCoordinates<N>, Quantity<Length>)> for Element<2, G, N, O>
where
    Self: FiniteElement<G, M, N, N>,
{
    fn from(
        (reference_nodal_coordinates, thickness): (
            PlanarElementNodalReferenceCoordinates<N>,
            Quantity<Length>,
        ),
    ) -> Self {
        let (derivatives, weights) = Recomputed::tables::<Element<2, G, N, O>>();
        let recomputed = Recomputed::new(reference_nodal_coordinates, &derivatives, &weights);
        Self {
            gradient_vectors: (0..G)
                .map(|point| recomputed.gradient_vectors(point))
                .collect(),
            integration_weights: (0..G)
                .map(|point| recomputed.integration_area(point) * thickness)
                .collect(),
        }
    }
}

impl<const G: usize, const N: usize, const O: usize> SolidItem for Element<2, G, N, O> {
    type Coordinates = PlanarElementNodalCoordinates<N>;
    type Velocities = PlanarElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        self.gradient_vectors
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
    fn deformation_gradient_rates(
        &self,
        _: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        self.gradient_vectors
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
}

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Elastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_stress(deformation_gradient)
            })
            .collect_at_points::<FirstPiolaKirchhoffStressList<G>>()?;
        Ok(first_piola_kirchhoff_stresses
            .iter()
            .zip(
                self.gradient_vectors
                    .iter()
                    .zip(self.integration_weights.iter()),
            )
            .map(
                |(first_piola_kirchhoff_stress, (gradient_vectors, &integration_weight))| {
                    gradient_vectors
                        .iter()
                        .map(|gradient_vector| {
                            force(
                                first_piola_kirchhoff_stress,
                                gradient_vector,
                                integration_weight,
                            )
                        })
                        .collect()
                },
            )
            .sum())
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_tangent_stiffnesses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .map(|deformation_gradient| {
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(deformation_gradient)
            })
            .collect_at_points::<FirstPiolaKirchhoffTangentStiffnessList<G>>()?;
        Ok(first_piola_kirchhoff_tangent_stiffnesses
            .iter()
            .zip(
                self.gradient_vectors
                    .iter()
                    .zip(self.integration_weights.iter()),
            )
            .map(
                |(
                    first_piola_kirchhoff_tangent_stiffness,
                    (gradient_vectors, &integration_weight),
                )| {
                    gradient_vectors
                        .iter()
                        .map(|gradient_vector_a| {
                            gradient_vectors
                                .iter()
                                .map(|gradient_vector_b| {
                                    stiffness(
                                        first_piola_kirchhoff_tangent_stiffness,
                                        gradient_vector_a,
                                        gradient_vector_b,
                                        integration_weight,
                                    )
                                })
                                .collect()
                        })
                        .collect()
                },
            )
            .sum())
    }
}

impl<C, const G: usize, const N: usize, const O: usize> HyperelasticItem<PlaneStrain<C>>
    for Element<2, G, N, O>
where
    C: Hyperelastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        self.deformation_gradients(nodal_coordinates)
            .iter()
            .zip(self.integration_weights.iter())
            .map(|(deformation_gradient, &integration_weight)| {
                Ok::<_, ConstitutiveError>(
                    constitutive_model.helmholtz_free_energy_density(deformation_gradient)?
                        * integration_weight,
                )
            })
            .sum_at_points()
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod test;
