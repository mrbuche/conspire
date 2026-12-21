use super::super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, elastic::Elastic},
    },
    domain::{
        NodalCoordinates,
        item::solid::elastic::{
            ElasticItem, nodal_forces_contracted, nodal_stiffnesses_contracted,
        },
    },
    math::{Current, TensorRank1, TensorRank2},
    units::{Force, ForcePerLength},
};

type NodalForce = TensorRank1<2, Current, Force>;
type NodalStiffness = TensorRank2<2, Current, Current, ForcePerLength>;

impl<C> ElasticItem<PlaneStrain<C>> for Node<2>
where
    C: Elastic,
{
    type Forces = Vec<NodalForce>;
    type Stiffnesses = Vec<Vec<NodalStiffness>>;
    type Error = ConstitutiveError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> Result<Vec<NodalForce>, ConstitutiveError> {
        nodal_forces_contracted(self, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> Result<Vec<Vec<NodalStiffness>>, ConstitutiveError> {
        nodal_stiffnesses_contracted(self, constitutive_model, nodal_coordinates)
    }
}
