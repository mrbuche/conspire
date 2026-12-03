use crate::{
    constitutive::{ConstitutiveError, solid::hyperelastic_plastic::HyperelasticPlastic},
    domain::block::element::solid::{
        hyperelastic_plastic::HyperelasticPlasticElement, plastic::PlasticStateVariables,
    },
    math::{Quantity, Tensor, TensorArray},
    mechanics::{DeformationGradient, DeformationGradientPlastic},
    units::Energy,
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{SolidElement, elastic_plastic::ElasticPlasticVirtualElement},
    },
};

pub trait HyperelasticPlasticVirtualElement<C>
where
    C: HyperelasticPlastic,
    Self: ElasticPlasticVirtualElement<C> + HyperelasticPlasticElement<C, 1>,
{
}

impl<T, C> HyperelasticPlasticVirtualElement<C> for T
where
    C: HyperelasticPlastic,
    T: ElasticPlasticVirtualElement<C> + HyperelasticPlasticElement<C, 1>,
{
}

impl<C> HyperelasticPlasticElement<C, 1> for Element
where
    C: HyperelasticPlastic,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates,
        state_variables: &PlasticStateVariables<1>,
    ) -> Result<Quantity<Energy>, VirtualElementError> {
        let polyhedron_energy = self
            .deformation_gradients(nodal_coordinates)
            .iter()
            .zip(state_variables)
            .zip(self.integration_weights())
            .map(
                |((deformation_gradient, state_variable), integration_weight)| {
                    Ok(constitutive_model
                        .helmholtz_free_energy_density(deformation_gradient, &state_variable.0)?
                        * integration_weight)
                },
            )
            .sum::<Result<Quantity<Energy>, ConstitutiveError>>()?;
        let scale =
            self.stabilization_scale(constitutive_model.first_piola_kirchhoff_tangent_stiffness(
                &DeformationGradient::identity(),
                &DeformationGradientPlastic::identity(),
            )?);
        Ok(polyhedron_energy + self.stabilization_energy(scale, nodal_coordinates))
    }
}
