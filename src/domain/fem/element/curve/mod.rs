pub mod linear;

use crate::{
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement, GradientVectors, IntegrationWeights,
    },
    math::{Quantity, Reference, Tensor, TensorList, TensorRank1, TensorRank1List},
    units::{Area, Length, ReciprocalLength, Volume},
};
use core::fmt::{self, Debug, Formatter};

const M: usize = 1;

pub type ElementNodalLengths<const P: usize> = TensorList<Quantity<Length>, P>;

/// A curve element, an element along a curve in any number of dimensions.
#[derive(Clone)]
pub struct CurveElement<const D: usize, const G: usize, const N: usize, const O: usize> {
    gradient_vectors: GradientVectors<D, G, N>,
    integration_weights: IntegrationWeights<G, Volume>,
    reference_tangents: TensorRank1List<D, Reference, G>,
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> CurveElement<D, G, N, O> {
    /// The gradients of the shape functions along the curve, at the integration points.
    pub fn gradient_vectors(&self) -> &GradientVectors<D, G, N> {
        &self.gradient_vectors
    }
    /// The reference unit vectors along the curve, at the integration points.
    pub fn reference_tangents(&self) -> &TensorRank1List<D, Reference, G> {
        &self.reference_tangents
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> Debug
    for CurveElement<D, G, N, O>
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let element = match (G, N, O) {
            (1, 2, 1) => "LinearLine",
            _ => panic!(),
        };
        write!(f, "{element} {{ D: {D}, G: {G}, N: {N} }}",)
    }
}

pub trait CurveFiniteElement<const D: usize, const G: usize, const N: usize, const P: usize>
where
    Self: FiniteElement<G, M, N, P>,
{
    /// The vector along the curve at each integration point, the derivative of the coordinates
    /// with respect to the parametric coordinate.
    fn bases<I>(
        nodal_coordinates: &TensorRank1List<D, I, P, Length>,
    ) -> TensorRank1List<D, I, G, Length> {
        Self::shape_functions_gradients_at_integration_points()
            .iter()
            .map(|shape_functions_gradients| {
                shape_functions_gradients
                    .iter()
                    .zip(nodal_coordinates)
                    .map(|(shape_functions_gradient, nodal_coordinate)| {
                        shape_functions_gradient
                            .iter()
                            .map(|standard_gradient_operator_m| {
                                nodal_coordinate * standard_gradient_operator_m
                            })
                            .sum::<TensorRank1<_, _, _>>()
                    })
                    .sum()
            })
            .collect()
    }
    /// The vector along the curve at each integration point that is reciprocal to the basis.
    fn dual_bases<I>(
        nodal_coordinates: &TensorRank1List<D, I, P, Length>,
    ) -> TensorRank1List<D, I, G, ReciprocalLength> {
        Self::bases(nodal_coordinates)
            .into_iter()
            .map(|basis| &basis / (&basis * &basis))
            .collect()
    }
    /// The unit vector along the curve at each integration point.
    fn tangents<I>(
        nodal_coordinates: &TensorRank1List<D, I, P, Length>,
    ) -> TensorRank1List<D, I, G> {
        Self::bases(nodal_coordinates)
            .into_iter()
            .map(|basis| basis.normalized())
            .collect()
    }
    /// The length of the curve that each node has, which is half of it for each node of a line.
    fn nodal_lengths(
        reference_coordinates: &ElementNodalReferenceCoordinates<P, D>,
    ) -> ElementNodalLengths<P> {
        let shape_functions = Self::shape_functions_at_integration_points();
        let lengths = Self::bases(reference_coordinates)
            .into_iter()
            .zip(Self::parametric_weights())
            .map(|(basis, parametric_weight)| basis.norm() * parametric_weight)
            .collect::<IntegrationWeights<G, _>>();
        (0..P)
            .map(|a| {
                shape_functions
                    .iter()
                    .zip(&lengths)
                    .map(|(shape_functions, length)| shape_functions[a] * length)
                    .sum()
            })
            .collect()
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize, const P: usize>
    CurveFiniteElement<D, G, N, P> for CurveElement<D, G, N, O>
where
    Self: FiniteElement<G, M, N, P>,
{
}

impl<const D: usize, const G: usize, const N: usize, const O: usize>
    From<(ElementNodalReferenceCoordinates<N, D>, Quantity<Area>)> for CurveElement<D, G, N, O>
where
    Self: CurveFiniteElement<D, G, N, N>,
{
    fn from(
        (reference_nodal_coordinates, area): (
            ElementNodalReferenceCoordinates<N, D>,
            Quantity<Area>,
        ),
    ) -> Self {
        let integration_weights = Self::bases(&reference_nodal_coordinates)
            .into_iter()
            .zip(Self::parametric_weights())
            .map(|(reference_basis, parametric_weight)| {
                reference_basis.norm() * parametric_weight * area
            })
            .collect();
        let gradient_vectors = Self::shape_functions_gradients_at_integration_points()
            .into_iter()
            .zip(Self::dual_bases(&reference_nodal_coordinates))
            .map(|(standard_gradient_operator, reference_dual_basis)| {
                standard_gradient_operator
                    .iter()
                    .map(|standard_gradient_operator_a| {
                        standard_gradient_operator_a
                            .iter()
                            .map(|standard_gradient_operator_a_m| {
                                &reference_dual_basis * standard_gradient_operator_a_m
                            })
                            .sum()
                    })
                    .collect()
            })
            .collect();
        Self {
            gradient_vectors,
            integration_weights,
            reference_tangents: Self::tangents(&reference_nodal_coordinates),
        }
    }
}
