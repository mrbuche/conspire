//! Domain discretization methods.

#[cfg(all(test, feature = "vem", feature = "fem"))]
mod test;

pub mod block;
#[cfg(feature = "cbm")]
pub mod cbm;
#[cfg(feature = "fem")]
pub mod decomposition;
mod error;
#[cfg(any(feature = "elements", feature = "fem"))]
pub mod fem;
pub mod item;
#[cfg(feature = "meshfree")]
pub mod meshfree;
#[cfg(any(feature = "cbm", feature = "fem", feature = "sph", feature = "vem"))]
mod model;
#[cfg(any(feature = "cbm", feature = "sph"))]
pub mod nodal;
#[cfg(feature = "sph")]
pub mod sph;
pub(crate) mod time_scale;
#[cfg(feature = "vem")]
pub mod vem;

pub use error::{AtItems, ElementModelError, ForEachAtItems, ItemError, Locate, Source};
#[cfg(any(feature = "cbm", feature = "fem", feature = "sph", feature = "vem"))]
pub use model::*;
