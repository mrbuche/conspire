use crate::{
    constitutive::{ConstitutiveError, solid::hyperelastic_viscoplastic::HyperelasticViscoplastic},
    domain::block::element::solid::{
        hyperelastic_viscoplastic::HyperelasticViscoplasticElement,
        viscoplastic::ViscoplasticStateVariables,
    },
    math::{Differentiable, Quantity, Tensor, TensorArray},
    mechanics::{DeformationGradient, DeformationGradientPlastic},
    units::Energy,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{SolidElement, elastic_viscoplastic::ElasticViscoplasticVirtualElement},
    },
};

pub trait HyperelasticViscoplasticVirtualElement<C, Y>
where
    C: HyperelasticViscoplastic<Y>,
    Y: Differentiable + Tensor,
    Self: ElasticViscoplasticVirtualElement<C, Y> + HyperelasticViscoplasticElement<C, 1, Y>,
{
}

impl<T, C, Y> HyperelasticViscoplasticVirtualElement<C, Y> for T
where
    C: HyperelasticViscoplastic<Y>,
    Y: Differentiable + Tensor,
    T: ElasticViscoplasticVirtualElement<C, Y> + HyperelasticViscoplasticElement<C, 1, Y>,
{
}

impl<C, Y> HyperelasticViscoplasticElement<C, 1, Y> for Element
where
    C: HyperelasticViscoplastic<Y>,
    Y: Differentiable + Tensor,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &ViscoplasticStateVariables<1, Y>,
    ) -> Result<Quantity<Energy>, VirtualElementError> {
        let polyhedron_energy = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .zip(self.integration_weights())
            .map(
                |((deformation_gradient, state_variable), integration_weight)| {
                    let (deformation_gradient_p, _) = state_variable.into();
                    Ok::<_, ConstitutiveError>(
                        constitutive_model.helmholtz_free_energy_density(
                            deformation_gradient,
                            deformation_gradient_p,
                        )? * integration_weight,
                    )
                },
            )
            .sum::<Result<Quantity<Energy>, _>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientPlastic::identity(),
            )?);
        Ok(polyhedron_energy + self.stabilization_energy(scale, nodal_coordinates))
    }
}
