pub mod elastic_plastic;
pub mod elastic_viscoplastic;
pub mod hyperelastic_plastic;
pub mod hyperelastic_viscoplastic;

use crate::{
    constitutive::solid::Solid,
    domain::{block::solid::SolidItems, element::solid::SolidElement, solid::SolidElements},
    mechanics::{DeformationGradientRates, DeformationGradients},
    vem::{NodalCoordinates, NodalVelocities, block::Block, element::solid::SolidVirtualElement},
};

pub type NodalDampingsSolid = crate::domain::solid::NodalDampingsSolid<3>;
pub type NodalForcesSolid = crate::domain::solid::NodalForcesSolid<3>;
pub type NodalStiffnessesSolid = crate::domain::solid::NodalStiffnessesSolid<3>;
pub type NodalStiffnessesSolidSymmetric = crate::domain::solid::NodalStiffnessesSolidSymmetric<3>;

impl<C, F, R> SolidItems for Block<C, F, R>
where
    F: SolidVirtualElement,
{
    type Model = C;
    type Item = F;
    fn model(&self) -> &C {
        self.constitutive_model()
    }
    fn item(&self, item: usize) -> &F {
        &self.elements()[item]
    }
    fn with_coordinates<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates,
        function: impl FnOnce(&<F as SolidElement>::Coordinates) -> T,
    ) -> T {
        function(&Self::element_coordinates(
            nodal_coordinates,
            &self.elements_nodes()[item],
        ))
    }
    fn with_coordinates_and_velocities<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates,
        nodal_velocities: &NodalVelocities,
        function: impl FnOnce(&<F as SolidElement>::Coordinates, &<F as SolidElement>::Velocities) -> T,
    ) -> T {
        let nodes = &self.elements_nodes()[item];
        function(
            &Self::element_coordinates(nodal_coordinates, nodes),
            &Self::element_coordinates(nodal_velocities, nodes),
        )
    }
}

impl<C, F, R> SolidElements for Block<C, F, R>
where
    C: Solid,
    F: SolidVirtualElement,
{
    type DeformationGradients = DeformationGradients;
    type DeformationGradientRates = DeformationGradientRates;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &NodalCoordinates,
    ) -> Vec<Self::DeformationGradients> {
        self.elements()
            .iter()
            .zip(self.elements_nodes())
            .map(|(element, nodes)| {
                element.deformation_gradients(&Self::element_coordinates(nodal_coordinates, nodes))
            })
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &NodalCoordinates,
        nodal_velocities: &NodalVelocities,
    ) -> Vec<Self::DeformationGradientRates> {
        self.elements()
            .iter()
            .zip(self.elements_nodes())
            .map(|(element, nodes)| {
                element.deformation_gradient_rates(
                    &Self::element_coordinates(nodal_coordinates, nodes),
                    &Self::element_coordinates(nodal_velocities, nodes),
                )
            })
            .collect()
    }
}
