use super::super::super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        solid::{PlaneStrain, elastic::Elastic},
    },
    domain::{
        NodalCoordinates,
        item::solid::{
            SolidItem,
            elastic::ElasticItem,
            projection::{force, restrict},
        },
    },
    math::{ContractSecondFourthWithFirst, Current, TensorRank1, TensorRank2},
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
        let first_piola_kirchhoff_stress = constitutive_model
            .first_piola_kirchhoff_stress(&self.deformation_gradients(nodal_coordinates))?;
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector| {
                force(&first_piola_kirchhoff_stress, gradient_vector, self.volume)
            })
            .collect())
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &NodalCoordinates<2>,
    ) -> Result<Vec<Vec<NodalStiffness>>, ConstitutiveError> {
        let first_piola_kirchhoff_tangent_stiffness = constitutive_model
            .first_piola_kirchhoff_tangent_stiffness(
                &self.deformation_gradients(nodal_coordinates),
            )?;
        let first_piola_kirchhoff_tangent_stiffness =
            restrict::<2, _>(&first_piola_kirchhoff_tangent_stiffness);
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        first_piola_kirchhoff_tangent_stiffness
                            .contract_second_fourth_with_first(gradient_vector_a, gradient_vector_b)
                            * self.volume
                    })
                    .collect()
            })
            .collect())
    }
}
