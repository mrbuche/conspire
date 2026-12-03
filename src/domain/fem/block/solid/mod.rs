pub mod elastic;
pub mod elastic_plastic;
pub mod elastic_viscoplastic;
pub mod hyperelastic;
pub mod hyperelastic_plastic;
pub mod hyperelastic_viscoplastic;

use crate::{
    constitutive::solid::Solid,
    domain::{block::solid::SolidItems, element::solid::SolidElement},
    fem::{NodalCoordinates, NodalVelocities, block::Block, element::solid::SolidFiniteElement},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
};

pub use crate::domain::solid::SolidElements;

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H> SolidItems
    for Block<C, F, G, M, N, P, R, H>
where
    F: SolidFiniteElement<G, M, N, P>,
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
        nodal_coordinates: &NodalCoordinates<3>,
        function: impl FnOnce(&<F as SolidElement>::Coordinates) -> T,
    ) -> T {
        function(&Self::element_coordinates(
            nodal_coordinates,
            &self.connectivity().iter().as_slice()[item],
        ))
    }
    fn with_coordinates_and_velocities<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
        function: impl FnOnce(&<F as SolidElement>::Coordinates, &<F as SolidElement>::Velocities) -> T,
    ) -> T {
        let nodes = &self.connectivity().iter().as_slice()[item];
        function(
            &Self::element_coordinates(nodal_coordinates, nodes),
            &Self::element_coordinates(nodal_velocities, nodes),
        )
    }
}

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H> SolidElements
    for Block<C, F, G, M, N, P, R, H>
where
    C: Solid,
    F: SolidFiniteElement<G, M, N, P>,
{
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Vec<Self::DeformationGradients> {
        self.elements()
            .iter()
            .zip(self.connectivity())
            .map(|(element, nodes)| {
                element.deformation_gradients(&Self::element_coordinates(nodal_coordinates, nodes))
            })
            .collect()
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
    ) -> Vec<Self::DeformationGradientRates> {
        self.elements()
            .iter()
            .zip(self.connectivity())
            .map(|(element, nodes)| {
                element.deformation_gradient_rates(
                    &Self::element_coordinates(nodal_coordinates, nodes),
                    &Self::element_coordinates(nodal_velocities, nodes),
                )
            })
            .collect()
    }
}
