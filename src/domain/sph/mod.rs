//! Smoothed particle hydrodynamics.
//!
//! The particles are the nodes of a total Lagrangian method: each particle stands for a volume
//! $`V_i`$ and is bonded to the particles within the support radius $`R`$ of it in the reference
//! configuration. The neighbors are found once, when the particles are set up, and stay what they
//! are as the particles move.
//!
//! **Gradient vectors**
//!
//! The gradient vector of the bond from particle $`i`$ to its neighbor $`j`$ is
//!
//! ```math
//! \boldsymbol{g}_{ij}=V_j\,\boldsymbol{L}_i\,\nabla W(\boldsymbol{X}_j-\boldsymbol{X}_i),\qquad
//! \boldsymbol{L}_i=\Big[\sum_j V_j\,\nabla W(\boldsymbol{X}_j-\boldsymbol{X}_i)\otimes(\boldsymbol{X}_j-\boldsymbol{X}_i)\Big]^{-1},
//! ```
//!
//! where $`W`$ is the [`Kernel`] and the correction $`\boldsymbol{L}_i`$ makes a linear field
//! exact, so that $`\sum_j\boldsymbol{g}_{ij}\otimes\boldsymbol{X}_j=\boldsymbol{I}`$. The bond of
//! a particle to itself is $`-\sum_{j\ne i}\boldsymbol{g}_{ij}`$, and comes last, so that a
//! constant field has no gradient. The correction cannot be made, and setting up the particles
//! fails with a [`ParticleError`], when the neighbors of a particle do not span space.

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
