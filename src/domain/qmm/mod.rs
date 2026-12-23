//! Quasi-meshfree methods.

#[cfg(test)]
mod test;

mod basis;
pub mod block;
mod discretization;
mod gradient;
mod integration;
mod model;
mod penalty;
mod products;

pub use basis::Basis;
pub use discretization::{Discretization, Planar, Support};
pub use gradient::{GradientVector, Gradients};
pub use model::*;
pub use penalty::Penalty;
pub use products::InnerProducts;
