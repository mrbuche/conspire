use super::Block;
use crate::{math::Quantity, units::Density};

pub trait Densities {
    fn at(&self, node: usize) -> Quantity<Density>;
}

pub type NodalDensities = Vec<Quantity<Density>>;

impl Densities for NodalDensities {
    fn at(&self, node: usize) -> Quantity<Density> {
        self[node]
    }
}

impl Densities for Quantity<Density> {
    fn at(&self, _node: usize) -> Quantity<Density> {
        *self
    }
}

impl<C, R, const D: usize> Block<C, R, D> {
    pub fn with_density<S>(self, density: S) -> Block<C, S, D> {
        Block {
            constitutive_model: self.constitutive_model,
            nodes: self.nodes,
            density,
        }
    }
    pub fn density(&self) -> &R {
        &self.density
    }
}
