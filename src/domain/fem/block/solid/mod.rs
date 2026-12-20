pub mod averaged;
pub(super) mod density;
pub mod elastic;
pub mod elastic_viscoplastic;
pub mod hyperelastic;
pub mod mass;
pub mod volume;

use crate::{
    constitutive::solid::Solid,
    domain::{block::solid::SolidItems, item::solid::SolidItem},
    fem::{NodalCoordinates, NodalVelocities, block::Block, element::FiniteElement},
    math::{Current, TensorRank1List},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Length, Velocity},
};

use crate::domain::solid::SolidElements;

impl<C, F, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize, R, H>
    SolidItems<D> for Block<C, F, G, M, N, P, R, H>
where
    F: FiniteElement<G, M, N, P>
        + SolidItem<
            Coordinates = TensorRank1List<D, Current, N, Length>,
            Velocities = TensorRank1List<D, Current, N, Velocity>,
        >,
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
        nodal_coordinates: &NodalCoordinates<D>,
        function: impl FnOnce(&<F as SolidItem>::Coordinates) -> T,
    ) -> T {
        function(&Self::element_coordinates(
            nodal_coordinates,
            &self.connectivity().iter().as_slice()[item],
        ))
    }
    fn with_coordinates_and_velocities<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        function: impl FnOnce(&<F as SolidItem>::Coordinates, &<F as SolidItem>::Velocities) -> T,
    ) -> T {
        let nodes = &self.connectivity().iter().as_slice()[item];
        function(
            &Self::element_coordinates(nodal_coordinates, nodes),
            &Self::element_coordinates(nodal_velocities, nodes),
        )
    }
}

impl<C, F, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize, R, H>
    SolidElements<D> for Block<C, F, G, M, N, P, R, H>
where
    C: Solid,
    F: FiniteElement<G, M, N, P>
        + SolidItem<
            Coordinates = TensorRank1List<D, Current, N, Length>,
            Velocities = TensorRank1List<D, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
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
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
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
