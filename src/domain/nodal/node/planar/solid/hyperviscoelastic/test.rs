use super::*;
use crate::{
    domain::{
        NodalVelocities,
        item::solid::{hyperelastic::HyperelasticItem, viscoelastic::ViscoelasticItem},
        nodal::node::planar::solid::test::{
            STEP, coordinates, hyperviscoelastic_material, moved, neo_hookean, node, tolerance,
        },
    },
    math::{Scalar, assert::AssertionError},
};

#[test]
fn the_elastic_forces_are_the_derivatives_of_the_energy() -> Result<(), AssertionError> {
    let node = node();
    let at_rest = NodalVelocities::<2>::zero(4);
    let forces = ViscoelasticItem::nodal_forces(
        &node,
        &hyperviscoelastic_material(),
        &coordinates(),
        &at_rest,
    )?;
    (0..4).try_for_each(|neighbor| {
        (0..2).try_for_each(|axis| {
            let energy = |by: Scalar| {
                HyperviscoelasticItem::helmholtz_free_energy(
                    &node,
                    &hyperviscoelastic_material(),
                    &moved(by, neighbor, axis),
                )
                .unwrap()
                .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[neighbor][axis].value(),
                &((energy(STEP) - energy(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn the_energy_is_that_of_the_hyperelastic_model_of_the_same_material() -> Result<(), AssertionError>
{
    let node = node();
    let hyperviscoelastic = HyperviscoelasticItem::helmholtz_free_energy(
        &node,
        &hyperviscoelastic_material(),
        &coordinates(),
    )?;
    let hyperelastic = HyperelasticItem::helmholtz_free_energy(
        &node,
        &PlaneStrain(neo_hookean()),
        &coordinates(),
    )?;
    tolerance(1e-12).eq_within_tols(hyperviscoelastic.value(), &hyperelastic.value())
}
