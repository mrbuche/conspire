//! Whether a run of explicit integration checks that its time step is stable.

#[cfg(test)]
mod test;

use crate::math::{Scalar, integrate::IntegrationError};

/// Takes the steps that are given, however large they are.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unchecked;

/// Checks each step against the fastest time scale of the elements, and a step above the
/// fraction `safety` of the stability limit is an error.
///
/// The estimate assembles the element tangents, and is refreshed every `interval` evaluations
/// of the bound, which for the integrators here is every step. It is that of the lumped masses
/// and heat capacities, which consistent ones exceed, so only a run with the lumped ones can be
/// checked.
#[derive(Clone, Copy, Debug)]
pub struct Checked {
    pub safety: Scalar,
    pub interval: usize,
}

/// The latest estimate of what bounds the step, which is made anew every `interval`
/// evaluations of the bound, starting with the first.
pub(crate) struct Estimates<T> {
    interval: usize,
    evaluations: usize,
    latest: Option<T>,
}

impl<T: Copy> Estimates<T> {
    pub(crate) fn new(interval: usize) -> Result<Self, IntegrationError> {
        if interval == 0 {
            Err(IntegrationError::Intermediate(
                "The interval between estimates of the time scale must be at least one."
                    .to_string(),
            ))
        } else {
            Ok(Self {
                interval,
                evaluations: 0,
                latest: None,
            })
        }
    }
    /// The estimate for this evaluation, from `estimate` when one is due.
    pub(crate) fn at_evaluation(
        &mut self,
        estimate: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let latest = match self.latest {
            Some(latest) if !self.evaluations.is_multiple_of(self.interval) => latest,
            _ => estimate()?,
        };
        self.latest = Some(latest);
        self.evaluations += 1;
        Ok(latest)
    }
}
