use super::*;
use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::hyperviscous::Newtonian,
        solid::{PlaneStrain, hyperelastic::NeoHookean},
    },
    math::{Quantity, Reference, Scalar, TensorRank1, assert::Assert},
    units::{Length, ReciprocalLength, Stress, Velocity, Viscosity, Volume},
};

pub(super) const STEP: Scalar = 1e-6;

pub(super) type HyperviscoelasticMaterial = PlaneStrain<Canonical<NeoHookean, Newtonian>>;

pub(super) fn neo_hookean() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

pub(super) fn hyperviscoelastic_material() -> HyperviscoelasticMaterial {
    PlaneStrain(Canonical::from((
        neo_hookean(),
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    )))
}

pub(super) fn tolerance(value: Scalar) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

pub(super) fn node() -> Node<2> {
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

pub(super) fn coordinates() -> NodalCoordinates<2> {
    vec![[1.05, 0.02], [-1.0, -0.02], [0.04, 1.0], [-0.05, -0.9]].into()
}

pub(super) fn velocities() -> NodalVelocities<2> {
    vec![[0.12, -0.05], [-0.1, 0.07], [0.03, 0.11], [0.02, -0.06]].into()
}

pub(super) fn moved(by: Scalar, neighbor: usize, axis: usize) -> NodalCoordinates<2> {
    let mut coordinates = coordinates();
    coordinates[neighbor][axis] += Quantity::<Length>::new(by);
    coordinates
}

pub(super) fn sped(by: Scalar, neighbor: usize, axis: usize) -> NodalVelocities<2> {
    let mut velocities = velocities();
    velocities[neighbor][axis] += Quantity::<Velocity>::new(by);
    velocities
}
