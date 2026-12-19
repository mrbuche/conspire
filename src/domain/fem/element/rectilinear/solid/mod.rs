mod elastic;

use super::{M, RectilinearElementNodalCoordinates, RectilinearElementNodalVelocities};
use crate::{
    domain::item::solid::SolidItem,
    fem::element::{
        Element,
        solid::{deformation_gradient_rates, deformation_gradients},
    },
    math::{Current, TensorRank1List, TensorRank2List2D},
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Force, ForcePerLength},
};

pub type RectilinearElementNodalForcesSolid<const N: usize> = TensorRank1List<M, Current, N, Force>;
pub type RectilinearElementNodalStiffnessesSolid<const N: usize> =
    TensorRank2List2D<M, Current, Current, N, N, ForcePerLength>;

impl<const G: usize, const N: usize, const O: usize> SolidItem for Element<1, G, N, O> {
    type Coordinates = RectilinearElementNodalCoordinates<N>;
    type Velocities = RectilinearElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &RectilinearElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        deformation_gradients(&self.gradient_vectors, nodal_coordinates)
    }
    fn deformation_gradient_rates(
        &self,
        _: &RectilinearElementNodalCoordinates<N>,
        nodal_velocities: &RectilinearElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        deformation_gradient_rates(&self.gradient_vectors, nodal_velocities)
    }
}
