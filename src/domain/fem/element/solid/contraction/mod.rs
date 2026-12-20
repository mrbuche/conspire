use super::{ElementNodalForcesSolid, ElementNodalStiffnessesSolid};
use crate::{
    domain::item::solid::{
        SolidItem,
        projection::{forces, stiffnesses},
    },
    fem::element::Element,
    mechanics::{
        DeformationGradientList, FirstPiolaKirchhoffStressList,
        FirstPiolaKirchhoffTangentStiffnessList,
    },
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

impl<const G: usize, const N: usize, const O: usize> Contracted<G> for Element<3, G, N, O> {
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
}

impl<const G: usize, const N: usize, const O: usize> ForcesFromStresses<G> for Element<3, G, N, O> {
    #[inline]
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStressList<G>,
        _: &Self::Coordinates,
    ) -> Self::Forces {
        forces(stresses, &self.gradient_vectors, &self.integration_weights)
    }
}

impl<const G: usize, const N: usize, const O: usize> StiffnessesFromTangents<G>
    for Element<3, G, N, O>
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
