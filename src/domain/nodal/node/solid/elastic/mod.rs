use super::super::Node;
use crate::{
    constitutive::{ConstitutiveError, solid::elastic::Elastic},
    domain::{
        NodalCoordinates,
        item::solid::elastic::{
            ElasticItem, nodal_forces_contracted, nodal_stiffnesses_contracted,
        },
    },
    math::{Current, TensorRank1, TensorRank2},
    units::{Force, ForcePerLength},
};

type NodalForce = TensorRank1<3, Current, Force>;
type NodalStiffness = TensorRank2<3, Current, Current, ForcePerLength>;

impl<C> ElasticItem<C> for Node
where
    C: Elastic,
{
    type Forces = Vec<NodalForce>;
    type Stiffnesses = Vec<Vec<NodalStiffness>>;
    type Error = ConstitutiveError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Vec<NodalForce>, ConstitutiveError> {
        nodal_forces_contracted(self, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Vec<Vec<NodalStiffness>>, ConstitutiveError> {
        nodal_stiffnesses_contracted(self, constitutive_model, nodal_coordinates)
    }
}
