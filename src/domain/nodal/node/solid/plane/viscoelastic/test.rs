use super::*;
use crate::{
    constitutive::{
        canonical::Canonical, fluid::hyperviscous::Newtonian, solid::elastic::AlmansiHamelEulerian,
    },
    math::{
        Quantity, Reference, Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Length, ReciprocalLength, Stress, Velocity, Viscosity, Volume},
};

const STEP: Scalar = 1e-6;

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

fn tolerance(value: Scalar) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

fn node() -> Node<2> {
    let gradient_vectors: Vec<TensorRank1<2, Reference, ReciprocalLength>> = vec![
        [0.5, 0.05].into(),
        [-0.45, 0.0].into(),
        [0.02, 0.5].into(),
        [-0.07, -0.55].into(),
    ];
    Node::new(
        Quantity::<Volume>::new(0.37),
        vec![0, 1, 2, 3],
        gradient_vectors,
    )
}

fn coordinates() -> NodalCoordinates<2> {
    vec![[1.05, 0.02], [-1.0, -0.02], [0.04, 1.0], [-0.05, -0.9]].into()
}

fn velocities() -> NodalVelocities<2> {
    vec![[0.12, -0.05], [-0.1, 0.07], [0.03, 0.11], [0.02, -0.06]].into()
}

fn moved(by: Scalar, neighbor: usize, axis: usize) -> NodalCoordinates<2> {
    let mut coordinates = coordinates();
    coordinates[neighbor][axis] += Quantity::<Length>::new(by);
    coordinates
}

fn sped(by: Scalar, neighbor: usize, axis: usize) -> NodalVelocities<2> {
    let mut velocities = velocities();
    velocities[neighbor][axis] += Quantity::<Velocity>::new(by);
    velocities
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
