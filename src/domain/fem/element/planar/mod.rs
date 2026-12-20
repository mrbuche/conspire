#[cfg(test)]
mod test;

mod diffusion;
mod integration;
mod multiphysics;
mod quadrilateral;
mod solid;
mod thermal;
mod triangle;

pub use self::{
    quadrilateral::Quadrilateral,
    solid::{
        PlanarElementNodalDampingsSolid, PlanarElementNodalForcesSolid,
        PlanarElementNodalStiffnessesSolid,
    },
    triangle::Triangle,
};

use crate::{
    fem::element::{
        Element, FiniteElement, IntegrationWeights, ParametricCoordinate, ParametricCoordinates,
        ParametricReference, Recomputed, ShapeFunctions, ShapeFunctionsGradients,
        surface::SurfaceElement,
    },
    math::{Current, Quantity, Reference, ScalarList, TensorRank1List},
    units::{Length, Velocity, Volume},
};

const M: usize = 2;

/// A planar element, an element in the plane extruded by a thickness.
///
/// Its nodes are in the plane, and what it computes for them is the volume of the extrusion,
/// which the element that it holds has in its integration weights. It keeps the thickness
/// because the sides of the element, which are extruded edges, have an area that depends on it.
#[derive(Clone, Debug)]
pub struct Planar<const G: usize, const N: usize, const O: usize> {
    element: Element<2, G, N, O>,
    thickness: Quantity<Length>,
}

impl<const G: usize, const N: usize, const O: usize> Planar<G, N, O> {
    /// The thickness that the element is extruded by.
    pub fn thickness(&self) -> Quantity<Length> {
        self.thickness
    }
}

impl<const G: usize, const N: usize, const O: usize>
    From<(PlanarElementNodalReferenceCoordinates<N>, Quantity<Length>)> for Planar<G, N, O>
where
    Element<2, G, N, O>: From<(PlanarElementNodalReferenceCoordinates<N>, Quantity<Length>)>,
{
    fn from(
        (reference_nodal_coordinates, thickness): (
            PlanarElementNodalReferenceCoordinates<N>,
            Quantity<Length>,
        ),
    ) -> Self {
        Self {
            element: (reference_nodal_coordinates, thickness).into(),
            thickness,
        }
    }
}

pub type PlanarElementNodalCoordinates<const N: usize> = TensorRank1List<M, Current, N, Length>;
pub type PlanarElementNodalVelocities<const N: usize> = TensorRank1List<M, Current, N, Velocity>;
pub type PlanarElementNodalReferenceCoordinates<const N: usize> =
    TensorRank1List<M, Reference, N, Length>;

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

impl<const G: usize, const N: usize, const O: usize, const P: usize> FiniteElement<G, M, N, P>
    for Planar<G, N, O>
where
    Element<2, G, N, O>: FiniteElement<G, M, N, P>,
{
    fn integration_points() -> ParametricCoordinates<G, M> {
        Element::<2, G, N, O>::integration_points()
    }
    fn integration_weights(&self) -> &IntegrationWeights<G, Volume> {
        self.element.integration_weights()
    }
    fn parametric_reference() -> ParametricReference<M, N> {
        Element::<2, G, N, O>::parametric_reference()
    }
    fn parametric_weights() -> ScalarList<G> {
        Element::<2, G, N, O>::parametric_weights()
    }
    fn shape_functions(parametric_coordinate: ParametricCoordinate<M>) -> ShapeFunctions<P> {
        Element::<2, G, N, O>::shape_functions(parametric_coordinate)
    }
    fn shape_functions_gradients(
        parametric_coordinate: ParametricCoordinate<M>,
    ) -> ShapeFunctionsGradients<M, P> {
        Element::<2, G, N, O>::shape_functions_gradients(parametric_coordinate)
    }
}
