use crate::{
    fem::element::{IntegrationData, planar::Planar},
    math::{Quantity, Reference, TensorRank1List},
    units::{ReciprocalLength, Volume},
};

impl<const G: usize, const N: usize, const O: usize> IntegrationData<G, N, 2> for Planar<G, N, O> {
    fn gradient_vectors_at(
        &self,
        point: usize,
    ) -> TensorRank1List<2, Reference, N, ReciprocalLength> {
        self.element.gradient_vectors_at(point)
    }
    fn integration_weight_at(&self, point: usize) -> Quantity<Volume> {
        self.element.integration_weight_at(point)
    }
}
