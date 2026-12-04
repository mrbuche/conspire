//! Smoothed particle hydrodynamics.

mod kernel;
#[cfg_attr(not(test), allow(dead_code))]
mod search;

pub use kernel::Kernel;
