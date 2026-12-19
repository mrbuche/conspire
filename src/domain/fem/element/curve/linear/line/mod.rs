#[cfg(all(test, feature = "fem"))]
mod test;

use crate::{
    fem::element::{
        FiniteElement, IntegrationWeights, ParametricCoordinate, ParametricCoordinates,
        ParametricReference, ShapeFunctions, ShapeFunctionsGradients,
        curve::{M, linear::LinearCurveElement},
    },
    math::ScalarList,
    units::Volume,
};

const G: usize = 1;
const N: usize = 2;
const P: usize = N;

/// A line, the linear curve element with two nodes, in any number of dimensions.
pub type Line<const D: usize = 3> = LinearCurveElement<D, G, N>;

impl<const D: usize> FiniteElement<G, M, N, P> for Line<D> {
    fn integration_points() -> ParametricCoordinates<G, M> {
        [[0.5]].into()
    }
    fn integration_weights(&self) -> &IntegrationWeights<G, Volume> {
        &self.integration_weights
    }
    fn parametric_reference() -> ParametricReference<M, N> {
        [[0.0], [1.0]].into()
    }
    fn parametric_weights() -> ScalarList<G> {
        [1.0; G].into()
    }
    fn shape_functions(parametric_coordinate: ParametricCoordinate<M>) -> ShapeFunctions<N> {
        let [xi] = parametric_coordinate.into();
        [1.0 - xi, xi].into()
    }
    fn shape_functions_gradients(
        _parametric_coordinate: ParametricCoordinate<M>,
    ) -> ShapeFunctionsGradients<M, N> {
        [[-1.0], [1.0]].into()
    }
}
