//! Smoothed particle hydrodynamics.

mod error;
mod kernel;
#[cfg_attr(not(test), allow(dead_code))]
mod node;
#[cfg_attr(not(test), allow(dead_code))]
mod search;

#[cfg(test)]
mod test;

pub use error::ParticleError;
pub use kernel::Kernel;
