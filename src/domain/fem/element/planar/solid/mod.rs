#[cfg(test)]
mod test;

mod elastic;
mod elastic_hyperviscous;
mod hyperelastic;
mod hyperviscoelastic;
mod mass;
mod viscoelastic;
mod volume;

use super::{M, PlanarElementNodalCoordinates, PlanarElementNodalVelocities};
use crate::{
    domain::item::solid::SolidItem,
    fem::element::{
        Element,
        planar::Planar,
        solid::{deformation_gradient_rates, deformation_gradients},
    },
    math::{Current, TensorRank1List, TensorRank2List2D},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Force, ForcePerLength, ForcePerVelocity},
};

pub type PlanarElementNodalForcesSolid<const N: usize> = TensorRank1List<M, Current, N, Force>;
pub type PlanarElementNodalStiffnessesSolid<const N: usize> =
    TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>;
pub type PlanarElementNodalDampingsSolid<const N: usize> =
    TensorRank2List2D<M, Current, Current, N, N, ForcePerVelocity>;

impl<const G: usize, const N: usize, const O: usize> SolidItem for Element<2, G, N, O> {
    type Coordinates = PlanarElementNodalCoordinates<N>;
    type Velocities = PlanarElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        deformation_gradients(&self.gradient_vectors, nodal_coordinates)
    }
    fn deformation_gradient_rates(
        &self,
        _: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        deformation_gradient_rates(&self.gradient_vectors, nodal_velocities)
    }
}

impl<const G: usize, const N: usize, const O: usize> SolidItem for Planar<G, N, O> {
    type Coordinates = PlanarElementNodalCoordinates<N>;
    type Velocities = PlanarElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        self.element.deformation_gradients(nodal_coordinates)
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        self.element
            .deformation_gradient_rates(nodal_coordinates, nodal_velocities)
    }
}
