#[cfg(test)]
mod test;

use crate::{
    fem::element::{
        ElementNodalReferenceCoordinates,
        curve::{CurveElement, CurveFiniteElement},
    },
    math::{
        Current, Quantity, Tensor, TensorRank1, TensorRank1List, TensorRank2, TensorRank2List2D,
    },
    units::{Dimensionless, ForcePerLength, Length, Stress},
};

/// The loads on a curve in the plane, which is the side of a body in the plane.
///
/// This is the analogue of the loads of a surface in space, which are on the side of a body in
/// space, and the same loads here are per unit thickness, because the body has the thickness and
/// not the curve. The nodes of the curve are numbered so that the body is to its left, which
/// is the order that goes counterclockwise around the body.
pub trait PlanarCurveFiniteElement<const G: usize, const N: usize, const P: usize>
where
    Self: CurveFiniteElement<2, G, N, P>,
{
    /// The forces of a dead traction per unit reference length on the curve, per unit thickness,
    /// which are the traction times the length that each node has.
    fn traction_forces(
        reference_coordinates: &ElementNodalReferenceCoordinates<P, 2>,
        traction: &TensorRank1<2, Current, Stress>,
    ) -> TensorRank1List<2, Current, P, ForcePerLength> {
        Self::nodal_lengths(reference_coordinates)
            .into_iter()
            .map(|length| traction * length)
            .collect()
    }
    /// The forces of a pressure on the curve, per unit thickness, which pushes into the body and
    /// follows the curve as it moves, so that they depend on the current coordinates.
    fn pressure_forces(
        nodal_coordinates: &TensorRank1List<2, Current, P, Length>,
        pressure: Quantity<Stress>,
    ) -> TensorRank1List<2, Current, P, ForcePerLength> {
        let shape_functions = Self::shape_functions_at_integration_points();
        let normals = Self::bases(nodal_coordinates)
            .into_iter()
            .zip(Self::parametric_weights())
            .map(|(basis, parametric_weight)| rotation() * basis * parametric_weight)
            .collect::<TensorRank1List<_, _, G, _>>();
        (0..P)
            .map(|a| {
                shape_functions
                    .iter()
                    .zip(&normals)
                    .map(|(shape_functions, normal)| normal * shape_functions[a])
                    .sum::<TensorRank1<_, _, _>>()
                    * -pressure
            })
            .collect()
    }
    /// The derivatives of the forces of a pressure on the curve, per unit thickness, with respect
    /// to its coordinates, which do not depend on them because the forces are linear in them.
    fn pressure_stiffnesses(
        pressure: Quantity<Stress>,
    ) -> TensorRank2List2D<2, Current, Current, P, P, Stress> {
        let shape_functions = Self::shape_functions_at_integration_points();
        let gradients = Self::shape_functions_gradients_at_integration_points();
        (0..P)
            .map(|a| {
                (0..P)
                    .map(|b| {
                        let coupling = shape_functions
                            .iter()
                            .zip(&gradients)
                            .zip(Self::parametric_weights())
                            .map(|((shape_functions, gradients), parametric_weight)| {
                                shape_functions[a] * gradients[b][0] * parametric_weight
                            })
                            .sum::<Quantity>();
                        rotation() * (-pressure * coupling)
                    })
                    .collect()
            })
            .collect()
    }
}

/// The rotation by a quarter turn that takes a vector along a curve to the vector across it that
/// points out of the body, for a body to the left of the curve.
fn rotation() -> TensorRank2<2, Current, Current, Dimensionless> {
    [[0.0, 1.0], [-1.0, 0.0]].into()
}

impl<const G: usize, const N: usize, const O: usize, const P: usize>
    PlanarCurveFiniteElement<G, N, P> for CurveElement<2, G, N, O>
where
    Self: CurveFiniteElement<2, G, N, P>,
{
}
