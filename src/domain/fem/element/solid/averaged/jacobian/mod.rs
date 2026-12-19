#[cfg(test)]
mod test;

use crate::{
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement, IntegrationWeights, ParametricCoordinate,
        ParametricCoordinates, ParametricReference, ShapeFunctions, ShapeFunctionsGradients,
    },
    math::ScalarList,
};
use core::fmt::Debug;

/// Averages the Jacobian over the element, weighting each point by its integration weight.
///
/// The mean is the ratio of the current volume to the reference volume of the element.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VolumeAverage;

/// An element whose deformation gradients share one Jacobian, averaged over the element by `A`.
///
/// Each deformation gradient is rescaled by `(J̄/J)^(1/D)`, which gives it the averaged Jacobian
/// `J̄` and leaves the rest of the deformation at its point alone. Everything else about the
/// element, its points, weights, and shape functions, is the element `E` that it wraps, in
/// space or in the plane.
#[derive(Clone, Debug)]
pub struct AveragedJacobianElement<E, A = VolumeAverage> {
    element: E,
    #[expect(dead_code, reason = "the solid item of the next layer reads it")]
    averaging: A,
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
