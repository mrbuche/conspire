use crate::domain::block::element::{
    AtPoints,
    solid::projection::{forces, stiffnesses},
};
use crate::{
    constitutive::solid::elastic_viscoplastic::ElasticViscoplastic,
    domain::block::element::solid::elastic_viscoplastic::ElasticViscoplasticElement,
    fem::element::{
        Element, ElementNodalCoordinates, FiniteElement, FiniteElementError,
        solid::{
            ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidElement,
            SolidFiniteElement,
            viscoplastic::{ViscoplasticEvolution, ViscoplasticStateVariables},
        },
    },
    math::{Differentiable, Tensor},
    mechanics::{FirstPiolaKirchhoffStressList, FirstPiolaKirchhoffTangentStiffnessList},
};

pub trait ElasticViscoplasticFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
    Y,
> where
    C: ElasticViscoplastic<Y>,
    Self: SolidFiniteElement<G, M, N, P>
        + ElasticViscoplasticElement<
            C,
            G,
            Y,
            Forces = ElementNodalForcesSolid<N>,
            Stiffnesses = ElementNodalStiffnessesSolid<N>,
            Error = FiniteElementError,
        >,
    Y: Differentiable + Tensor,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize, Y>
    ElasticViscoplasticFiniteElement<C, G, M, N, P, Y> for T
where
    C: ElasticViscoplastic<Y>,
    T: SolidFiniteElement<G, M, N, P>
        + ElasticViscoplasticElement<
            C,
            G,
            Y,
            Forces = ElementNodalForcesSolid<N>,
            Stiffnesses = ElementNodalStiffnessesSolid<N>,
            Error = FiniteElementError,
        >,
    Y: Differentiable + Tensor,
{
}

impl<C, const G: usize, const N: usize, const O: usize, Y> ElasticViscoplasticElement<C, G, Y>
    for Element<3, G, N, O>
where
    C: ElasticViscoplastic<Y>,
    Self: SolidFiniteElement<G, 3, N, N>,
    Y: Differentiable + Tensor,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
    ) -> Result<ElementNodalForcesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_stresses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                let (deformation_gradient_p, _) = state_variable.into();
                constitutive_model
                    .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_p)
            })
            .collect_at_points::<FirstPiolaKirchhoffStressList<G>>()?;
        Ok(forces(
            &first_piola_kirchhoff_stresses,
            self.gradient_vectors(),
            self.integration_weights(),
        ))
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
    ) -> Result<ElementNodalStiffnessesSolid<N>, FiniteElementError> {
        let first_piola_kirchhoff_tangent_stiffnesses = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                let (deformation_gradient_p, _) = state_variable.into();
                constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                    deformation_gradient,
                    deformation_gradient_p,
                )
            })
            .collect_at_points::<FirstPiolaKirchhoffTangentStiffnessList<G>>()?;
        Ok(stiffnesses(
            &first_piola_kirchhoff_tangent_stiffnesses,
            self.gradient_vectors(),
            self.integration_weights(),
        ))
    }
    fn state_variables_evolution(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
    ) -> Result<ViscoplasticEvolution<G, Y>, FiniteElementError> {
        self.deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .map(|(deformation_gradient, state_variable)| {
                constitutive_model.state_variables_evolution(deformation_gradient, state_variable)
            })
            .collect_at_points::<ViscoplasticEvolution<G, Y>>()
            .map_err(Into::into)
    }
}
