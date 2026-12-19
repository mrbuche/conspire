#[cfg(test)]
mod test;

mod bar;
mod solid;

pub use self::{
    bar::Bar,
    solid::{RectilinearElementNodalForcesSolid, RectilinearElementNodalStiffnessesSolid},
};

use crate::{
    fem::element::{
        Element, FiniteElement, IntegrationWeights, ParametricCoordinate, ParametricCoordinates,
        ParametricReference, Recomputed, ShapeFunctions, ShapeFunctionsGradients,
        curve::CurveElement,
    },
    math::{Current, Quantity, Reference, ScalarList, TensorRank1List},
    units::{Area, Length, Velocity, Volume},
};

const M: usize = 1;

pub type RectilinearElementNodalCoordinates<const N: usize> =
    TensorRank1List<M, Current, N, Length>;
pub type RectilinearElementNodalVelocities<const N: usize> =
    TensorRank1List<M, Current, N, Velocity>;
pub type RectilinearElementNodalReferenceCoordinates<const N: usize> =
    TensorRank1List<M, Reference, N, Length>;

impl<const G: usize, const N: usize, const O: usize, const P: usize> FiniteElement<G, M, N, P>
    for Element<1, G, N, O>
where
    CurveElement<1, G, N, O>: FiniteElement<G, M, N, P>,
{
    fn integration_points() -> ParametricCoordinates<G, M> {
        CurveElement::<1, G, N, O>::integration_points()
    }
    fn integration_weights(&self) -> &IntegrationWeights<G, Volume> {
        &self.integration_weights
    }
    fn parametric_reference() -> ParametricReference<M, N> {
        CurveElement::<1, G, N, O>::parametric_reference()
    }
    fn parametric_weights() -> ScalarList<G> {
        CurveElement::<1, G, N, O>::parametric_weights()
    }
    fn shape_functions(parametric_coordinate: ParametricCoordinate<M>) -> ShapeFunctions<P> {
        CurveElement::<1, G, N, O>::shape_functions(parametric_coordinate)
    }
    fn shape_functions_gradients(
        parametric_coordinate: ParametricCoordinate<M>,
    ) -> ShapeFunctionsGradients<M, P> {
        CurveElement::<1, G, N, O>::shape_functions_gradients(parametric_coordinate)
    }
}

impl<const G: usize, const N: usize, const O: usize>
    From<(
        RectilinearElementNodalReferenceCoordinates<N>,
        Quantity<Area>,
    )> for Element<1, G, N, O>
where
    Self: FiniteElement<G, M, N, N>,
{
    fn from(
        (reference_nodal_coordinates, area): (
            RectilinearElementNodalReferenceCoordinates<N>,
            Quantity<Area>,
        ),
    ) -> Self {
        let (derivatives, weights) = Recomputed::tables::<Element<1, G, N, O>>();
        let recomputed = Recomputed::new(reference_nodal_coordinates, &derivatives, &weights);
        Self {
            gradient_vectors: (0..G)
                .map(|point| recomputed.gradient_vectors(point))
                .collect(),
            integration_weights: (0..G)
                .map(|point| recomputed.integration_length(point) * area)
                .collect(),
        }
    }
}
