use crate::{
    domain::{error::element::PointError, item::solid::SolidItem},
    mechanics::{
        DeformationGradient, FirstPiolaKirchhoffRateTangentStiffnessList,
        FirstPiolaKirchhoffStress, FirstPiolaKirchhoffTangentStiffness,
    },
};

/// The deformation gradients at the points of an item, which are any collection of them.
pub trait PointGradients {
    /// The deformation gradient at each point.
    fn points(&self) -> impl Iterator<Item = &DeformationGradient>;
}

impl<T> PointGradients for T
where
    for<'a> &'a T: IntoIterator<Item = &'a DeformationGradient>,
{
    fn points(&self) -> impl Iterator<Item = &DeformationGradient> {
        self.into_iter()
    }
}

/// An element that has the nodal forces and stiffnesses that come from the stresses and the
/// tangents at its points, which are the part of them that depends on how the element relates
/// its nodes to its points, and not on the constitutive model.
pub trait Contracted
where
    Self: SolidItem<DeformationGradients: PointGradients>,
{
    /// The nodal forces.
    type Forces;
    /// The nodal stiffnesses.
    type Stiffnesses;
    /// The first Piola-Kirchhoff stresses at the points, which is a list in the dimensions of
    /// the points of the element.
    type Stresses: FromIterator<FirstPiolaKirchhoffStress>;
    /// The first Piola-Kirchhoff tangent stiffnesses at the points.
    type Tangents: FromIterator<FirstPiolaKirchhoffTangentStiffness>;
    /// The error of an element, from the constitutive model at one of its points.
    type Error: From<PointError>;
}

/// An element whose nodal forces are from the stresses at its points.
pub trait ForcesFromStresses
where
    Self: Contracted,
{
    /// Calculates and returns the nodal forces from the first Piola-Kirchhoff stress at each point.
    fn contract_forces(
        &self,
        stresses: &Self::Stresses,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Forces;
}

/// An element whose nodal stiffnesses are from the tangents at its points.
pub trait StiffnessesFromTangents
where
    Self: Contracted,
{
    /// Calculates and returns the nodal stiffnesses from the first Piola-Kirchhoff tangent
    /// stiffness at each point.
    fn contract_stiffnesses(
        &self,
        tangents: &Self::Tangents,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Stiffnesses;
}

/// An element whose nodal stiffnesses are from the stresses and the tangents at its points.
pub trait StiffnessesFromStressesAndTangents
where
    Self: Contracted,
{
    /// Calculates and returns the nodal stiffnesses from the first Piola-Kirchhoff stress and
    /// tangent stiffness at each point.
    fn contract_stiffnesses_with_stresses(
        &self,
        stresses: &Self::Stresses,
        tangents: &Self::Tangents,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::Stiffnesses;
}

/// An element whose nodal dampings are from the rate tangents at its points.
pub trait DampingsFromRateTangents<const G: usize>: Contracted {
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
pub trait StiffnessesFromStressesTangentsAndRateTangents<const G: usize>: Contracted {
    /// Calculates and returns the nodal stiffnesses from the first Piola-Kirchhoff stress, tangent
    /// stiffness and rate tangent stiffness at each point.
    fn contract_stiffnesses_with_rates(
        &self,
        stresses: &Self::Stresses,
        tangents: &Self::Tangents,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnessList<G>,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Self::Stiffnesses;
}
