//! What the boundary conditions of a time integration hold.

#[cfg(test)]
mod test;

use crate::{
    domain::Stepping,
    math::{
        integrate::IntegrationError,
        optimize::{EqualityConstraint, Prescription},
    },
};
use alloc::collections::BTreeSet;

/// The degrees of freedom that are fixed, and those that are moved, out of the `count` of a
/// model. One that is both is fixed.
///
/// Multipliers are taken only by implicit steps, and linear constraints not at all.
pub(crate) fn fixed_and_moving(
    constraints: Vec<EqualityConstraint>,
    count: usize,
    stepping: Stepping,
    integrator: &str,
) -> Result<(BTreeSet<usize>, BTreeSet<usize>), IntegrationError> {
    let mut fixed = BTreeSet::new();
    let mut moving = BTreeSet::new();
    for constraint in constraints {
        match constraint {
            EqualityConstraint::None => {}
            EqualityConstraint::Fixed(indices) => fixed.extend(indices),
            EqualityConstraint::Multipliers(_) if stepping == Stepping::Explicit => {
                return Err(IntegrationError::Intermediate(format!(
                    "Constraints held by multipliers are not supported by {integrator}."
                )));
            }
            EqualityConstraint::Prescribed(entries) | EqualityConstraint::Multipliers(entries) => {
                entries.into_iter().for_each(|(index, prescription)| {
                    if prescription == Prescription::Initial {
                        fixed.insert(index);
                    } else {
                        moving.insert(index);
                    }
                })
            }
            EqualityConstraint::Linear(..) => {
                return Err(IntegrationError::Intermediate(format!(
                    "Linear constraints are not supported by {integrator}."
                )));
            }
        }
    }
    moving.retain(|index| !fixed.contains(index));
    if let Some(index) = fixed.union(&moving).find(|&&index| index >= count) {
        return Err(IntegrationError::Intermediate(format!(
            "The degree of freedom {index} that a boundary condition holds is not in the model."
        )));
    }
    Ok((fixed, moving))
}
