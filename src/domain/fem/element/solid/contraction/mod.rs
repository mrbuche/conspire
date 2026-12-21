use crate::{
    domain::item::solid::{
        SolidItem,
        projection::{dampings, forces, stiffnesses},
    },
    fem::element::Element,
    math::{Current, TensorRank1List, TensorRank2List2D},
    mechanics::{
        DeformationGradientList, FirstPiolaKirchhoffRateTangentStiffnessList,
        FirstPiolaKirchhoffStressList, FirstPiolaKirchhoffTangentStiffnessList,
    },
    units::{Force, ForcePerLength, ForcePerVelocity},
};

/// An element that has the nodal forces and stiffnesses that come from the stresses and the
/// tangents at its points, which are the part of them that depends on how the element relates
/// its nodes to its points, and not on the constitutive model.
pub trait Contracted<const G: usize>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    /// The nodal forces.
    type Forces;
    /// The nodal stiffnesses.
    type Stiffnesses;
}

/// An element whose nodal forces are from the stresses at its points.
pub trait ForcesFromStresses<const G: usize>
where
    Self: Contracted<G>,
{
    /// Calculates and returns the nodal forces from the first Piola-Kirchhoff stress at each point.
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Forces;
}

/// An element whose nodal stiffnesses are from the tangents at its points.
pub trait StiffnessesFromTangents<const G: usize>
where
    Self: Contracted<G>,
{
    /// Calculates and returns the nodal stiffnesses from the first Piola-Kirchhoff tangent
    /// stiffness at each point.
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Stiffnesses;
}

/// An element whose nodal stiffnesses are from the stresses and the tangents at its points.
pub trait StiffnessesFromStressesAndTangents<const G: usize>
where
    Self: Contracted<G>,
{
    /// Calculates and returns the nodal stiffnesses from the first Piola-Kirchhoff stress and
    /// tangent stiffness at each point.
    fn contract_stiffnesses_with_stresses(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Stiffnesses;
}

/// An element whose nodal dampings are from the rate tangents at its points.
pub trait DampingsFromRateTangents<const G: usize>: Contracted<G> {
    /// The nodal dampings.
    type Dampings;
    /// Calculates and returns the nodal dampings from the first Piola-Kirchhoff rate tangent
    /// stiffness at each point.
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Dampings;
}

/// An element whose nodal stiffnesses are from the stresses, the tangents and the rate tangents at
/// its points, and the velocities.
pub trait StiffnessesFromStressesTangentsAndRateTangents<const G: usize>: Contracted<G> {
    /// Calculates and returns the nodal stiffnesses from the first Piola-Kirchhoff stress, tangent
    /// stiffness and rate tangent stiffness at each point.
    fn contract_stiffnesses_with_rates(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Self::Stiffnesses;
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> Contracted<G>
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    type Forces = TensorRank1List<D, Current, N, Force>;
    type Stiffnesses = TensorRank2List2D<D, Current, Current, N, N, ForcePerLength>;
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> ForcesFromStresses<G>
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    #[inline]
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        _: &Self::Coordinates,
    ) -> Self::Forces {
        forces(stresses, &self.gradient_vectors, &self.integration_weights)
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> StiffnessesFromTangents<G>
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    #[inline]
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnessList<G>,
        _: &Self::Coordinates,
    ) -> Self::Stiffnesses {
        stiffnesses(tangents, &self.gradient_vectors, &self.integration_weights)
    }
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> DampingsFromRateTangents<G>
    for Element<D, G, N, O>
where
    Self: SolidItem<DeformationGradients = DeformationGradientList<G>>,
{
    type Dampings = TensorRank2List2D<D, Current, Current, N, N, ForcePerVelocity>;
    #[inline]
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        _: &Self::Coordinates,
    ) -> Self::Dampings {
        dampings(
            rate_tangents,
            &self.gradient_vectors,
            &self.integration_weights,
        )
    }
}
