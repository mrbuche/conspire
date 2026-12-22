//! Quasi-meshfree methods.

#[cfg(test)]
mod test;

mod basis;
mod gradient;
mod integration;
mod products;

pub use basis::Basis;
pub use gradient::{GradientVector, Gradients};
pub use products::InnerProducts;
