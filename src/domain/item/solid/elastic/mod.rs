pub trait ElasticItem<C>
where
    C: Elastic,
    Self: SolidItem,
{
    type Forces;
    type Stiffnesses;
    type Error;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
    ) -> Result<Self::Forces, Self::Error>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
    ) -> Result<Self::Stiffnesses, Self::Error>;
}

use crate::{
    constitutive::solid::elastic::Elastic,
    domain::{
        error::element::AtPoints,
        item::solid::{
            SolidItem,
            contraction::{
                Contracted, ForcesFromStresses, StiffnessesFromStressesAndTangents,
                StiffnessesFromTangents,
            },
        },
    },
};

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
fn stresses<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
) -> Result<E::Stresses, E::Error>
where
    C: Elastic,
    E: Contracted,
{
    Ok(element
        .deformation_gradients(nodal_coordinates)
        .as_ref()
        .iter()
        .map(|deformation_gradient| {
            constitutive_model.first_piola_kirchhoff_stress(deformation_gradient)
        })
        .collect_at_points()?)
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
fn tangents<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
) -> Result<E::Tangents, E::Error>
where
    C: Elastic,
    E: Contracted,
{
    Ok(element
        .deformation_gradients(nodal_coordinates)
        .as_ref()
        .iter()
        .map(|deformation_gradient| {
            constitutive_model.first_piola_kirchhoff_tangent_stiffness(deformation_gradient)
        })
        .collect_at_points()?)
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_forces_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
) -> Result<E::Forces, E::Error>
where
    C: Elastic,
    E: ForcesFromStresses,
{
    Ok(element.contract_forces(
        &stresses(element, constitutive_model, nodal_coordinates)?,
        nodal_coordinates,
    ))
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_stiffnesses_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
) -> Result<E::Stiffnesses, E::Error>
where
    C: Elastic,
    E: StiffnessesFromTangents,
{
    Ok(element.contract_stiffnesses(
        &tangents(element, constitutive_model, nodal_coordinates)?,
        nodal_coordinates,
    ))
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_stiffnesses_with_stresses_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
) -> Result<E::Stiffnesses, E::Error>
where
    C: Elastic,
    E: StiffnessesFromStressesAndTangents,
{
    Ok(element.contract_stiffnesses_with_stresses(
        &stresses(element, constitutive_model, nodal_coordinates)?,
        &tangents(element, constitutive_model, nodal_coordinates)?,
        nodal_coordinates,
    ))
}
