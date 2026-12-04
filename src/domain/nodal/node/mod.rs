#[cfg(feature = "cbm")]
pub mod diffusion;
#[cfg(feature = "cbm")]
pub mod solid;
#[cfg(feature = "cbm")]
pub mod thermal;

use crate::{
    math::{Quantity, Reference, TensorRank1},
    units::{ReciprocalLength, Volume},
};

pub(crate) type BondGradientVector = TensorRank1<3, Reference, ReciprocalLength>;

/// A node with the bonds to its neighbors: the volume it stands for, the neighbors it is
/// bonded to, and the gradient vector of each bond, in the reference configuration.
#[doc(hidden)]
pub struct Node {
    volume: Quantity<Volume>,
    neighbors: Vec<usize>,
    gradient_vectors: Vec<BondGradientVector>,
}

#[cfg_attr(not(feature = "cbm"), allow(dead_code))]
impl Node {
    pub(crate) fn new(
        volume: Quantity<Volume>,
        neighbors: Vec<usize>,
        gradient_vectors: Vec<BondGradientVector>,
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
    pub(crate) fn gradient_vectors(&self) -> &[BondGradientVector] {
        &self.gradient_vectors
    }
}
