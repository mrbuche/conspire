use super::super::Node;
use crate::{
    constitutive::{ConstitutiveError, solid::viscoelastic::Viscoelastic},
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

type NodalForce = TensorRank1<3, Current, Force>;
type NodalStiffness = TensorRank2<3, Current, Current, ForcePerLength>;
type NodalDamping = TensorRank2<3, Current, Current, ForcePerVelocity>;

impl<C> ViscoelasticItem<C> for Node
where
    C: Viscoelastic,
{
    type Forces = Vec<NodalForce>;
    type Stiffnesses = Vec<Vec<NodalStiffness>>;
    type Dampings = Vec<Vec<NodalDamping>>;
    type Error = ConstitutiveError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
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
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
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
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
    ) -> Result<Vec<Vec<NodalDamping>>, ConstitutiveError> {
        nodal_dampings_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}
