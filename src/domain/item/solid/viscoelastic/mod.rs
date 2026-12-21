use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    domain::{
        error::element::AtPoints,
        item::solid::{
            SolidItem,
            contraction::{
                ContractedWithRates, DampingsFromRateTangents, ForcesFromStresses,
                StiffnessesFromStressesTangentsAndRateTangents, StiffnessesFromTangents,
            },
        },
    },
};

pub trait ViscoelasticItem<C>
where
    C: Viscoelastic,
    Self: SolidItem,
{
    type Forces;
    type Stiffnesses;
    type Dampings;
    type Error;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Self::Forces, Self::Error>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Self::Stiffnesses, Self::Error>;
    fn nodal_dampings(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Result<Self::Dampings, Self::Error>;
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
fn stresses<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::Stresses, E::Error>
where
    C: Viscoelastic,
    E: ContractedWithRates,
{
    Ok(element
        .deformation_gradients(nodal_coordinates)
        .as_ref()
        .iter()
        .zip(
            element
                .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                .as_ref()
                .iter(),
        )
        .map(|(deformation_gradient, deformation_gradient_rate)| {
            constitutive_model
                .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
        })
        .collect_at_points()?)
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
fn tangents<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::Tangents, E::Error>
where
    C: Viscoelastic,
    E: ContractedWithRates,
{
    Ok(element
        .deformation_gradients(nodal_coordinates)
        .as_ref()
        .iter()
        .zip(
            element
                .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                .as_ref()
                .iter(),
        )
        .map(|(deformation_gradient, deformation_gradient_rate)| {
            constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                deformation_gradient,
                deformation_gradient_rate,
            )
        })
        .collect_at_points()?)
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
fn rate_tangents<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::RateTangents, E::Error>
where
    C: Viscoelastic,
    E: ContractedWithRates,
{
    Ok(element
        .deformation_gradients(nodal_coordinates)
        .as_ref()
        .iter()
        .zip(
            element
                .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
                .as_ref()
                .iter(),
        )
        .map(|(deformation_gradient, deformation_gradient_rate)| {
            constitutive_model.first_piola_kirchhoff_rate_tangent_stiffness(
                deformation_gradient,
                deformation_gradient_rate,
            )
        })
        .collect_at_points()?)
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_forces_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::Forces, E::Error>
where
    C: Viscoelastic,
    E: ForcesFromStresses + ContractedWithRates,
{
    Ok(element.contract_forces(
        &stresses(
            element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?,
        nodal_coordinates,
    ))
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_stiffnesses_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::Stiffnesses, E::Error>
where
    C: Viscoelastic,
    E: StiffnessesFromTangents + ContractedWithRates,
{
    Ok(element.contract_stiffnesses(
        &tangents(
            element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?,
        nodal_coordinates,
    ))
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_dampings_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::Dampings, E::Error>
where
    C: Viscoelastic,
    E: DampingsFromRateTangents,
{
    Ok(element.contract_dampings(
        &rate_tangents(
            element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?,
        nodal_coordinates,
    ))
}

#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn nodal_stiffnesses_with_rates_contracted<E, C>(
    element: &E,
    constitutive_model: &C,
    nodal_coordinates: &E::Coordinates,
    nodal_velocities: &E::Velocities,
) -> Result<E::Stiffnesses, E::Error>
where
    C: Viscoelastic,
    E: StiffnessesFromStressesTangentsAndRateTangents,
{
    Ok(element.contract_stiffnesses_with_rates(
        &stresses(
            element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?,
        &tangents(
            element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?,
        &rate_tangents(
            element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )?,
        nodal_coordinates,
        nodal_velocities,
    ))
}
