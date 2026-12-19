use super::*;
use crate::{
    domain::{
        item::solid::viscoelastic::ViscoelasticItem,
        nodal::node::planar::solid::test::{
            STEP, coordinates, hyperviscoelastic_material, node, sped, tolerance, velocities,
        },
    },
    math::{Scalar, assert::AssertionError},
};

fn at_rest() -> NodalVelocities<2> {
    NodalVelocities::<2>::zero(4)
}

#[test]
fn the_viscous_forces_are_the_derivatives_of_the_dissipation() -> Result<(), AssertionError> {
    let node = node();
    let elastic = ViscoelasticItem::nodal_forces(
        &node,
        &hyperviscoelastic_material(),
        &coordinates(),
        &at_rest(),
    )?;
    let forces = ViscoelasticItem::nodal_forces(
        &node,
        &hyperviscoelastic_material(),
        &coordinates(),
        &velocities(),
    )?;
    (0..4).try_for_each(|neighbor| {
        (0..2).try_for_each(|axis| {
            let dissipation = |by: Scalar| {
                node.viscous_dissipation(
                    &hyperviscoelastic_material(),
                    &coordinates(),
                    &sped(by, neighbor, axis),
                )
                .unwrap()
                .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[neighbor][axis].value() - elastic[neighbor][axis].value(),
                &((dissipation(STEP) - dissipation(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn the_forces_are_the_derivatives_of_the_dissipation_potential() -> Result<(), AssertionError> {
    let node = node();
    let forces = ViscoelasticItem::nodal_forces(
        &node,
        &hyperviscoelastic_material(),
        &coordinates(),
        &velocities(),
    )?;
    (0..4).try_for_each(|neighbor| {
        (0..2).try_for_each(|axis| {
            let potential = |by: Scalar| {
                node.dissipation_potential(
                    &hyperviscoelastic_material(),
                    &coordinates(),
                    &sped(by, neighbor, axis),
                )
                .unwrap()
                .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[neighbor][axis].value(),
                &((potential(STEP) - potential(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn a_node_at_rest_dissipates_nothing() -> Result<(), AssertionError> {
    let dissipation =
        node().viscous_dissipation(&hyperviscoelastic_material(), &coordinates(), &at_rest())?;
    tolerance(1e-12).eq_within_tols(dissipation.value(), &0.0)
}
