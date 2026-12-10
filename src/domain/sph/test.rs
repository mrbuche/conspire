use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{NodalCoordinates, NodalReferenceCoordinates},
    math::{Quantity, Scalar, Tensor},
    mechanics::{DeformationGradient, Displacement, ReferenceCoordinate},
    units::{Length, Stress, Volume},
};
use core::array::from_fn;

pub fn cloud(number: usize) -> Vec<ReferenceCoordinate> {
    cloud_in(number)
}

pub fn cloud_in<const D: usize>(number: usize) -> Vec<ReferenceCoordinate<D>> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        2.0 * ((state >> 11) as Scalar / (1_u64 << 53) as Scalar) - 1.0
    };
    (0..number).map(|_| from_fn(|_| next()).into()).collect()
}

pub fn lattice(side: usize, spacing: Scalar) -> Vec<ReferenceCoordinate> {
    (0..side * side * side)
        .map(|index| {
            [
                (index % side) as Scalar * spacing,
                (index / side % side) as Scalar * spacing,
                (index / (side * side)) as Scalar * spacing,
            ]
            .into()
        })
        .collect()
}

pub const SPACING: f64 = 0.1;
pub const GENERAL: [[f64; 3]; 3] = [[1.1, 0.05, 0.0], [0.0, 0.9, 0.02], [-0.03, 0.0, 1.2]];

pub fn material() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

pub fn support() -> Quantity<Length> {
    Quantity::new(2.5 * SPACING)
}

pub fn volumes(side: usize) -> Vec<Quantity<Volume>> {
    vec![Quantity::new(SPACING.powi(3)); side * side * side]
}

pub fn reference(side: usize) -> NodalReferenceCoordinates<3> {
    lattice(side, SPACING).into_iter().collect()
}

pub fn apply(
    gradient: [[f64; 3]; 3],
    reference: &NodalReferenceCoordinates<3>,
) -> NodalCoordinates<3> {
    let gradient = DeformationGradient::from(gradient);
    reference
        .iter()
        .map(|coordinate| &gradient * coordinate)
        .collect()
}

pub fn deformed(reference: &NodalReferenceCoordinates<3>) -> NodalCoordinates<3> {
    let mut coordinates = apply(GENERAL, reference);
    let middle = reference.len() / 2;
    coordinates[middle] += Displacement::from([0.01, -0.008, 0.006]);
    coordinates
}
