#[cfg(test)]
mod test;

use super::super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, viscoelastic::Viscoelastic},
    },
    domain::{
        NodalCoordinates, NodalVelocities,
        item::solid::viscoelastic::{
            ViscoelasticItem, nodal_dampings_contracted, nodal_forces_contracted,
            nodal_stiffnesses_contracted,
        },
    },
    math::{Current, TensorRank1, TensorRank2},
    units::{Force, ForcePerLength, ForcePerVelocity},
};

type NodalForce = TensorRank1<2, Current, Force>;
type NodalStiffness = TensorRank2<2, Current, Current, ForcePerLength>;
type NodalDamping = TensorRank2<2, Current, Current, ForcePerVelocity>;

impl<C> ViscoelasticItem<PlaneStrain<C>> for Node<2>
where
    C: Viscoelastic,
{
    type Forces = Vec<NodalForce>;
    type Stiffnesses = Vec<Vec<NodalStiffness>>;
    type Dampings = Vec<Vec<NodalDamping>>;
    type Error = ConstitutiveError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Vec<NodalForce>, ConstitutiveError> {
        nodal_forces_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Vec<Vec<NodalStiffness>>, ConstitutiveError> {
        nodal_stiffnesses_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
        nodal_velocities: &NodalVelocities<2>,
    ) -> Result<Vec<Vec<NodalDamping>>, ConstitutiveError> {
        nodal_dampings_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}
