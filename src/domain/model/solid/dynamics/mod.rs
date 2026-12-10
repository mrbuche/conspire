#[cfg(test)]
pub(crate) mod test;

mod explicit;
mod implicit;
pub(crate) mod motion;

pub use explicit::{ElasticExplicitDynamics, Execution, Stability};
pub use implicit::ElasticImplicitDynamics;

use crate::{
    domain::{NodalAccelerationsHistory, NodalCoordinatesHistory, NodalVelocitiesHistory},
    math::integrate::Times,
};

type Solution<const D: usize = 3> = (
    Times,
    NodalCoordinatesHistory<D>,
    NodalVelocitiesHistory<D>,
    NodalAccelerationsHistory<D>,
);
