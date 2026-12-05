//! Smoothed particle hydrodynamics.

mod block;
mod error;
mod kernel;
mod model;
mod node;
mod search;

#[cfg(test)]
pub(crate) mod test;

pub use error::ParticleError;
pub use kernel::Kernel;
pub use model::*;
