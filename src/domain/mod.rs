//! Domain discretization methods.

#[cfg(all(test, feature = "vem", feature = "fem"))]
mod test;

pub(crate) mod block;
#[cfg(feature = "cbm")]
pub mod cbm;
#[cfg(feature = "fem")]
pub mod decomposition;
pub(crate) mod element;
mod error;
#[cfg(any(feature = "elements", feature = "fem"))]
pub mod fem;
#[cfg(any(feature = "cbm", feature = "fem", feature = "vem"))]
mod model;
pub(crate) mod time_scale;
#[cfg(feature = "vem")]
pub mod vem;

pub use error::{AtItems, ElementModelError, ForEachAtItems, ItemError, Locate, Source};
#[cfg(any(feature = "cbm", feature = "fem", feature = "vem"))]
pub use model::*;
