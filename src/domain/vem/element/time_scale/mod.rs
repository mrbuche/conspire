#[cfg(test)]
mod test;

use crate::{
    domain::time_scale::{
        largest_eigenvalue as largest_eigenvalue_of, time_scale_exceeds as time_scale_exceeds_of,
        time_scale_from_eigenvalue,
    },
    math::{Quantity, Tensor},
    units::{ForcePerLength, Mass, RateSquared, Time},
    vem::element::solid::{ElementNodalStiffnessesSolid, mass::ElementNodalLumpedMasses},
};

/// The mass of each degree of freedom, for the stiffnesses and masses of the same nodes.
fn masses(
    nodal_stiffnesses: &ElementNodalStiffnessesSolid,
    nodal_lumped_masses: &ElementNodalLumpedMasses,
) -> Vec<Quantity<Mass>> {
    assert_eq!(
        nodal_stiffnesses.len(),
        nodal_lumped_masses.len(),
        "The stiffnesses and masses must have the same nodes."
    );
    (0..3 * nodal_lumped_masses.len())
        .map(|index| nodal_lumped_masses[index / 3])
        .collect()
}

/// The stiffness between two degrees of freedom.
fn stiffness(
    nodal_stiffnesses: &ElementNodalStiffnessesSolid,
) -> impl Fn(usize, usize) -> Quantity<ForcePerLength> + '_ {
    |row, column| nodal_stiffnesses[row / 3][column / 3][row % 3][column % 3]
}

/// The largest eigenvalue of $`M^{-1}K`$ for an element with the nodal stiffnesses
/// $`K`$ and the lumped masses $`M`$, by power iteration.
pub fn largest_eigenvalue(
    nodal_stiffnesses: &ElementNodalStiffnessesSolid,
    nodal_lumped_masses: &ElementNodalLumpedMasses,
) -> Quantity<RateSquared> {
    let masses = masses(nodal_stiffnesses, nodal_lumped_masses);
    largest_eigenvalue_of(masses.len(), stiffness(nodal_stiffnesses), &masses)
}

/// The fastest time scale of an element, the reciprocal of its highest angular frequency.
///
/// Infinite for an element that has no stiffness.
pub fn fastest_time_scale(
    nodal_stiffnesses: &ElementNodalStiffnessesSolid,
    nodal_lumped_masses: &ElementNodalLumpedMasses,
) -> Quantity<Time> {
    time_scale_from_eigenvalue(largest_eigenvalue(nodal_stiffnesses, nodal_lumped_masses))
}

/// Whether the fastest time scale of an element is certified to exceed `minimum`.
///
/// Certified by the inertia of an LDLᵀ factorization, so unlike [`fastest_time_scale`], which
/// approaches the highest frequency from below, it cannot pass an element that is too fast.
/// A time scale equal to `minimum`, up to rounding, is not certified.
pub fn time_scale_exceeds(
    nodal_stiffnesses: &ElementNodalStiffnessesSolid,
    nodal_lumped_masses: &ElementNodalLumpedMasses,
    minimum: Quantity<Time>,
) -> bool {
    let masses = masses(nodal_stiffnesses, nodal_lumped_masses);
    time_scale_exceeds_of(masses.len(), stiffness(nodal_stiffnesses), &masses, minimum)
}
