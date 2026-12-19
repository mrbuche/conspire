#[cfg(test)]
mod test;

use crate::{
    constitutive::ConstitutiveError,
    domain::error::element::{AtPoints, PointError},
    math::Quantity,
    units::Volume,
};
use core::{iter::Sum, ops::Mul};

/// The integral over an element of a density given at each integration point: the sum of
/// each density times the integration weight of its point.
///
/// A failure at a point is reported with the number of that point.
pub(crate) fn integrate<'a, T, S>(
    densities: impl IntoIterator<Item = Result<T, ConstitutiveError>>,
    integration_weights: impl IntoIterator<Item = &'a Quantity<Volume>>,
) -> Result<S, PointError>
where
    T: Mul<&'a Quantity<Volume>>,
    S: Sum<T::Output>,
{
    densities
        .into_iter()
        .zip(integration_weights)
        .map(|(density, integration_weight)| Ok(density? * integration_weight))
        .sum_at_points()
}
