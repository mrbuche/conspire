use super::*;
use crate::{
    constitutive::{
        canonical::Canonical, fluid::hyperviscous::Newtonian, solid::elastic::AlmansiHamelEulerian,
    },
    domain::nodal::node::planar::solid::test::{
        STEP, coordinates, moved, node, sped, tolerance, velocities,
    },
    math::{
        Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Stress, Viscosity},
};

type Material = PlaneStrain<Canonical<AlmansiHamelEulerian, Newtonian>>;

fn elastic() -> AlmansiHamelEulerian {
    AlmansiHamelEulerian {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn material() -> Material {
    PlaneStrain(Canonical::from((
        elastic(),
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    )))
}

#[test]
fn the_stiffnesses_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
    let node = node();
    let stiffnesses =
        ViscoelasticItem::nodal_stiffnesses(&node, &material(), &coordinates(), &velocities())?;
    (0..4).try_for_each(|b| {
        (0..2).try_for_each(|axis| {
            let forces = |by: Scalar| {
                ViscoelasticItem::nodal_forces(
                    &node,
                    &material(),
                    &moved(by, b, axis),
                    &velocities(),
                )
                .unwrap()
            };
            let (plus, minus) = (forces(STEP), forces(-STEP));
            (0..4).try_for_each(|a| {
                (0..2).try_for_each(|i| {
                    tolerance(1e-6).eq_within_tols(
                        stiffnesses[a][b][i][axis].value(),
                        &((plus[a][i].value() - minus[a][i].value()) / (2.0 * STEP)),
                    )
                })
            })
        })
    })
}

#[test]
fn the_dampings_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
    let node = node();
    let dampings =
        ViscoelasticItem::nodal_dampings(&node, &material(), &coordinates(), &velocities())?;
    (0..4).try_for_each(|b| {
        (0..2).try_for_each(|axis| {
            let forces = |by: Scalar| {
                ViscoelasticItem::nodal_forces(
                    &node,
                    &material(),
                    &coordinates(),
                    &sped(by, b, axis),
                )
                .unwrap()
            };
            let (plus, minus) = (forces(STEP), forces(-STEP));
            (0..4).try_for_each(|a| {
                (0..2).try_for_each(|i| {
                    tolerance(1e-6).eq_within_tols(
                        dampings[a][b][i][axis].value(),
                        &((plus[a][i].value() - minus[a][i].value()) / (2.0 * STEP)),
                    )
                })
            })
        })
    })
}

#[test]
fn a_node_at_rest_has_the_forces_of_the_elastic_model_alone() -> Result<(), AssertionError> {
    use crate::domain::item::solid::elastic::ElasticItem;
    let node = node();
    let at_rest = NodalVelocities::<2>::zero(4);
    let viscoelastic =
        ViscoelasticItem::nodal_forces(&node, &material(), &coordinates(), &at_rest)?;
    let elastic = ElasticItem::nodal_forces(&node, &PlaneStrain(elastic()), &coordinates())?;
    viscoelastic
        .iter()
        .zip(&elastic)
        .try_for_each(|(viscoelastic, elastic)| {
            Assert::default().eq_within_tols(viscoelastic, elastic)
        })
}
