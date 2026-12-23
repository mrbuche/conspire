use super::Block;
use crate::{domain::density::NoDensity, math::Quantity, units::Density};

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

/// What a block has its density in, which says what it has once given one.
pub trait TakeDensity<S> {
    type Output;
    fn take_density(self, density: S) -> Self::Output;
}

impl<S> TakeDensity<S> for NoDensity {
    type Output = S;
    fn take_density(self, density: S) -> S {
        density
    }
}

impl<S> TakeDensity<S> for Quantity<Density> {
    type Output = S;
    fn take_density(self, density: S) -> S {
        density
    }
}

impl<S> TakeDensity<S> for NodalDensities {
    type Output = S;
    fn take_density(self, density: S) -> S {
        density
    }
}

impl<C, R, const D: usize> Block<C, R, D> {
    pub fn with_density<S>(self, density: S) -> Block<C, R::Output, D>
    where
        R: TakeDensity<S>,
    {
        Block {
            constitutive_model: self.constitutive_model,
            nodes: self.nodes,
            density: self.density.take_density(density),
        }
    }
    pub fn density(&self) -> &R {
        &self.density
    }
}
