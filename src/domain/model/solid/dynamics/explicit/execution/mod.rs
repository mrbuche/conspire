//! Where the nodal forces of a run of explicit dynamics are computed.

#[cfg(all(test, feature = "cbm"))]
mod test;

use super::ElasticExplicitDynamics;
use crate::{
    domain::{
        ElementModelError, Model, NodalAccelerations, NodalCoordinates,
        boundary::LoadAt,
        solid::{
            NodalForcesSolid,
            elastic::{ParallelElasticElements, Workers},
            mass::InverseMass,
        },
    },
    math::{Quantity, Tensor, integrate::IntegrationError},
    units::Time,
};
use std::thread::available_parallelism;

/// How the nodal forces of a run of explicit dynamics are computed.
///
/// The choice never changes the results, which are identical in either case, and only the run
/// is affected: the threads and their storage are created when the run starts and dropped
/// when it ends.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Execution {
    /// On the calling thread, with nothing created for the run.
    #[default]
    Serial,
    /// On the given number of threads, which live for the run. Any number, including one,
    /// takes the parallel pathway, which [`Serial`](Self::Serial) avoids, and zero is as many
    /// threads as the machine offers.
    Threads(usize),
}

/// The threads and storage of one run.
pub(super) enum Run<S> {
    Serial,
    Parallel(Workers, S),
}

impl Execution {
    pub(super) fn start<B, const D: usize>(
        self,
        model: &Model<B, D>,
    ) -> Result<Run<B::Scratch>, IntegrationError>
    where
        B: ParallelElasticElements<D>,
    {
        let threads = match self {
            Self::Serial => return Ok(Run::Serial),
            Self::Threads(0) => available_parallelism().map_or(1, usize::from),
            Self::Threads(threads) => threads,
        };
        Ok(Run::Parallel(
            Workers::new(threads).map_err(IntegrationError::Intermediate)?,
            model.scratch(),
        ))
    }
}

impl<B, const D: usize> Model<B, D>
where
    B: ParallelElasticElements<D>,
{
    pub(super) fn nodal_accelerations_in(
        &self,
        run: &mut Run<B::Scratch>,
        nodal_coordinates: &NodalCoordinates<D>,
        time: Quantity<Time>,
        applied_loads: &impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>,
        masses: &impl InverseMass<D>,
    ) -> Result<NodalAccelerations<D>, ElementModelError> {
        match run {
            Run::Serial => self.nodal_accelerations(nodal_coordinates, time, applied_loads, masses),
            Run::Parallel(workers, scratch) => {
                let mut unbalanced_forces = NodalForcesSolid::zero(nodal_coordinates.len());
                self.nodal_forces_parallel_into(
                    scratch,
                    workers,
                    nodal_coordinates,
                    &mut unbalanced_forces,
                )?;
                applied_loads
                    .subtract_at(time, nodal_coordinates, &mut unbalanced_forces)
                    .map_err(|error| ElementModelError::new("the applied loads", error))?;
                Ok(masses.nodal_accelerations(&unbalanced_forces))
            }
        }
    }
}
