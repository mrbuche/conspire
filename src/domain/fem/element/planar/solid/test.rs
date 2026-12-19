use super::*;
use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::hyperviscous::Newtonian,
        solid::{PlaneStrain, hyperelastic::NeoHookean},
    },
    math::{Quantity, Scalar, assert::Assert},
    units::{Stress, Viscosity},
};

pub(super) const STEP: Scalar = 1e-6;

pub(super) fn tolerance(value: Scalar) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

pub(super) fn material() -> PlaneStrain<NeoHookean> {
    PlaneStrain(NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    })
}

pub(super) fn deformed<const N: usize>(
    reference: [[Scalar; 2]; N],
) -> PlanarElementNodalCoordinates<N> {
    reference
        .map(|[a, b]| {
            [
                1.1 * a + 0.2 * b + 0.03 * (3.0 * b).sin(),
                -0.1 * a + 0.9 * b + 0.03 * (2.0 * a).cos(),
            ]
        })
        .into()
}

pub(super) fn moved<const N: usize>(
    coordinates: &PlanarElementNodalCoordinates<N>,
    node: usize,
    axis: usize,
    by: Scalar,
) -> PlanarElementNodalCoordinates<N> {
    let mut coordinates = coordinates.clone();
    coordinates[node][axis] += Quantity::new(by);
    coordinates
}

pub(super) fn triangle_deformed() -> PlanarElementNodalCoordinates<3> {
    deformed([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
}

pub(super) fn quadrilateral_deformed() -> PlanarElementNodalCoordinates<4> {
    deformed([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
}

pub(super) fn velocities<const N: usize>(
    reference: [[Scalar; 2]; N],
) -> PlanarElementNodalVelocities<N> {
    reference
        .map(|[a, b]| [0.3 * a - 0.1 * b + 0.05, 0.2 * b + 0.07 * a - 0.02])
        .into()
}

pub(super) fn sped<const N: usize>(
    velocities: &PlanarElementNodalVelocities<N>,
    node: usize,
    axis: usize,
    by: Scalar,
) -> PlanarElementNodalVelocities<N> {
    let mut velocities = velocities.clone();
    velocities[node][axis] += Quantity::new(by);
    velocities
}

pub(super) fn hyperviscoelastic_material() -> HyperviscoelasticMaterial {
    PlaneStrain(Canonical::from((
        NeoHookean {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        },
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    )))
}

pub(super) const TRIANGLE: [[Scalar; 2]; 3] = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]];

pub(super) const QUADRILATERAL: [[Scalar; 2]; 4] = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];

pub(super) type HyperviscoelasticMaterial = PlaneStrain<Canonical<NeoHookean, Newtonian>>;
