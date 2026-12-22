//! Quasi-meshfree methods.

pub mod block;
mod discretization;
mod model;

pub use discretization::{Discretization, Support};
pub use model::*;
