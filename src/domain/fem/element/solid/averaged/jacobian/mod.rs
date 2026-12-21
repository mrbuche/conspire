#[cfg(test)]
mod test;

mod contraction;
mod elastic;
mod hyperelastic;
mod viscoelastic;

use crate::{
    domain::item::solid::{
        SolidItem,
        embed::{deformation_gradient as embed, deformation_gradient_rate as embed_rate},
    },
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement, IntegrationWeights, ParametricCoordinate,
        ParametricCoordinates, ParametricReference, ShapeFunctions, ShapeFunctionsGradients,
    },
    math::{
        Current, Projection, Quantity, Rank2, ScalarList, Tensor, TensorRank1, TensorRank1List,
    },
    mechanics::{DeformationGradient, DeformationGradientList, DeformationGradientRateList},
    units::{Length, Velocity, Volume},
};
use core::fmt::Debug;

/// Averages the Jacobian over the element, weighting each point by its integration weight.
///
/// The mean is the ratio of the current volume to the reference volume of the element.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VolumeAverage;

/// The coefficients of an average over the points of an element, which are dimensionless.
pub type Coefficients<const G: usize> = TensorRank1<G, Projection>;

/// How the Jacobians at the points of an element average into the one that they share.
pub trait Averaging {
    /// The coefficients `c`, which add up to one, of the average `J̄ = Σ c J`.
    fn coefficients<const G: usize>(
        &self,
        integration_weights: &IntegrationWeights<G, Volume>,
    ) -> Coefficients<G>;
}

/// A collection of elements whose deformation gradients can share an averaged Jacobian.
///
/// This is for a block, the blocks of a model, or a model, which gives the same collection with
/// each of its elements wrapped in an [`AveragedJacobianElement`].
pub trait AveragedJacobian {
    /// The collection with the Jacobian of each element averaged by `A`.
    type Output<A>;
    /// Gives the collection with the Jacobian of each element averaged by `averaging`.
    fn with_averaged_jacobian<A>(self, averaging: A) -> Self::Output<A>
    where
        A: Averaging + Copy;
}

impl Averaging for VolumeAverage {
    fn coefficients<const G: usize>(
        &self,
        integration_weights: &IntegrationWeights<G, Volume>,
    ) -> Coefficients<G> {
        let volume: Quantity<Volume> = integration_weights.iter().sum();
        integration_weights
            .iter()
            .map(|integration_weight| integration_weight / volume)
            .collect()
    }
}

/// An element whose deformation gradients share one Jacobian, averaged over the element by `A`.
///
/// Each deformation gradient is rescaled by `(J̄/J)^(1/D)`, which gives it the averaged Jacobian
/// `J̄` and leaves the rest of the deformation at its point alone. Everything else about the
/// element, its points, weights, and shape functions, is the element `E` that it wraps, in
/// space or in the plane.
#[derive(Clone, Debug)]
pub struct AveragedJacobianElement<E, A = VolumeAverage> {
    element: E,
    averaging: A,
}

/// The deformation gradient with its part in the first `M` dimensions scaled by `scale`.
///
/// What is out of the dimensions of the element is not stretched, so it is left as it is.
fn rescaled<const M: usize>(
    deformation_gradient: &DeformationGradient,
    scale: Quantity,
) -> DeformationGradient {
    embed(&(deformation_gradient.restrict::<M>() * scale))
}

impl<E, A> AveragedJacobianElement<E, A> {
    /// The element that is wrapped.
    pub fn element(&self) -> &E {
        &self.element
    }
}

impl<E, A> From<(E, A)> for AveragedJacobianElement<E, A> {
    fn from((element, averaging): (E, A)) -> Self {
        Self { element, averaging }
    }
}

impl<E, A, const N: usize> From<ElementNodalReferenceCoordinates<N>>
    for AveragedJacobianElement<E, A>
where
    E: From<ElementNodalReferenceCoordinates<N>>,
    A: Default,
{
    fn from(reference_nodal_coordinates: ElementNodalReferenceCoordinates<N>) -> Self {
        Self {
            element: reference_nodal_coordinates.into(),
            averaging: A::default(),
        }
    }
}

impl<E, A, W, const G: usize, const M: usize, const N: usize, const P: usize>
    FiniteElement<G, M, N, P, W> for AveragedJacobianElement<E, A>
where
    E: FiniteElement<G, M, N, P, W>,
    A: Clone + Debug,
{
    fn integration_points() -> ParametricCoordinates<G, M> {
        E::integration_points()
    }
    fn integration_weights(&self) -> &IntegrationWeights<G, W> {
        self.element.integration_weights()
    }
    fn parametric_reference() -> ParametricReference<M, N> {
        E::parametric_reference()
    }
    fn parametric_weights() -> ScalarList<G> {
        E::parametric_weights()
    }
    fn shape_functions(parametric_coordinate: ParametricCoordinate<M>) -> ShapeFunctions<P> {
        E::shape_functions(parametric_coordinate)
    }
    fn shape_functions_gradients(
        parametric_coordinate: ParametricCoordinate<M>,
    ) -> ShapeFunctionsGradients<M, P> {
        E::shape_functions_gradients(parametric_coordinate)
    }
}

impl<E, A> AveragedJacobianElement<E, A> {
    /// The coefficients of the average, the Jacobians of the points, and their average.
    fn jacobians<const G: usize, const M: usize, const N: usize>(
        &self,
        deformation_gradients: &DeformationGradientList<G>,
    ) -> (Coefficients<G>, TensorRank1<G, Projection>, Quantity)
    where
        E: FiniteElement<G, M, N, N>,
        A: Averaging,
    {
        let coefficients = self
            .averaging
            .coefficients(self.element.integration_weights());
        let jacobians = deformation_gradients
            .iter()
            .map(|deformation_gradient| deformation_gradient.restrict::<M>().determinant())
            .collect::<TensorRank1<G, _>>();
        let averaged_jacobian = &coefficients * &jacobians;
        (coefficients, jacobians, averaged_jacobian)
    }
}

impl<E, A, const G: usize, const M: usize, const N: usize> SolidItem
    for AveragedJacobianElement<E, A>
where
    E: FiniteElement<G, M, N, N>
        + SolidItem<
            Coordinates = TensorRank1List<M, Current, N, Length>,
            Velocities = TensorRank1List<M, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
    A: Averaging,
{
    type Coordinates = TensorRank1List<M, Current, N, Length>;
    type Velocities = TensorRank1List<M, Current, N, Velocity>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    /// The deformation gradients of the element with their Jacobians replaced by the average.
    ///
    /// The part of each in the dimensions of the element is scaled, and what is out of them,
    /// which is not stretched, is left as it is.
    fn deformation_gradients(
        &self,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
    ) -> DeformationGradientList<G> {
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        if G == 1 {
            return deformation_gradients;
        }
        let (_, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        deformation_gradients
            .iter()
            .zip(&jacobians)
            .map(|(deformation_gradient, &jacobian)| {
                let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                rescaled::<M>(deformation_gradient, scale)
            })
            .collect()
    }
    /// The rates of the deformation gradients of the element, which are their time derivatives.
    ///
    /// With the scale of a gradient `s = (J̄/J)^(1/M)`, the rate of its scaled gradient is
    /// `s Ḟ + ṡ F`, where `ṡ = s (J̄̇/J̄ - J̇/J) / M`, `J̇/J = tr(Ḟ F⁻¹)`, and the average `J̄̇` is
    /// the average of the `J̇`, as its coefficients do not change in time.
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &TensorRank1List<M, Current, N, Length>,
        nodal_velocities: &TensorRank1List<M, Current, N, Velocity>,
    ) -> DeformationGradientRateList<G> {
        let rates = self
            .element
            .deformation_gradient_rates(nodal_coordinates, nodal_velocities);
        if G == 1 {
            return rates;
        }
        let deformation_gradients = self.element.deformation_gradients(nodal_coordinates);
        let (coefficients, jacobians, averaged_jacobian) = self.jacobians(&deformation_gradients);
        let logarithmic_rates = deformation_gradients
            .iter()
            .zip(&rates)
            .map(|(deformation_gradient, rate)| {
                (rate.restrict::<M>() * deformation_gradient.restrict::<M>().inverse()).trace()
            })
            .collect::<TensorRank1<G, Projection, _>>();
        let averaged_logarithmic_rate = &coefficients
            * &jacobians
                .iter()
                .zip(&logarithmic_rates)
                .map(|(&jacobian, &logarithmic_rate)| jacobian * logarithmic_rate)
                .collect::<TensorRank1<G, _, _>>()
            / averaged_jacobian;
        deformation_gradients
            .iter()
            .zip(&rates)
            .zip(jacobians.iter().zip(&logarithmic_rates))
            .map(
                |((deformation_gradient, rate), (&jacobian, &logarithmic_rate))| {
                    let scale = (averaged_jacobian / jacobian).powf(1.0 / M as f64);
                    let scale_rate =
                        scale * (averaged_logarithmic_rate - logarithmic_rate) / M as f64;
                    embed_rate(
                        &(rate.restrict::<M>() * scale
                            + deformation_gradient.restrict::<M>() * scale_rate),
                    )
                },
            )
            .collect()
    }
}
