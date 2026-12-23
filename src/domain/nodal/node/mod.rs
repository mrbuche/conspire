pub mod diffusion;
pub mod solid;
pub mod thermal;

mod planar;

use crate::{
    math::{Quantity, Reference, TensorRank1},
    units::{ReciprocalLength, Volume},
};

pub(crate) type BondGradientVector<const D: usize = 3> =
    TensorRank1<D, Reference, ReciprocalLength>;

/// A node with the bonds to its neighbors: the volume it stands for, the neighbors it is
/// bonded to, and the gradient vector of each bond, in the reference configuration.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Node<const D: usize = 3> {
    volume: Quantity<Volume>,
    neighbors: Vec<usize>,
    gradient_vectors: Vec<BondGradientVector<D>>,
}

impl<const D: usize> Node<D> {
    pub(crate) fn new(
        volume: Quantity<Volume>,
        neighbors: Vec<usize>,
        gradient_vectors: Vec<BondGradientVector<D>>,
    ) -> Self {
        Self {
            volume,
            neighbors,
            gradient_vectors,
        }
    }
    pub(crate) fn volume(&self) -> Quantity<Volume> {
        self.volume
    }
    pub(crate) fn neighbors(&self) -> &[usize] {
        &self.neighbors
    }
    pub(crate) fn gradient_vectors(&self) -> &[BondGradientVector<D>] {
        &self.gradient_vectors
    }
}
