use super::*;
use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    fem::element::curve::linear::Line,
    math::{
        Current, Quantity, TensorRank1List,
        assert::{Assert, AssertionError},
    },
    units::{Area, Force, Length, Stress},
};
use core::array::from_fn;

const REFERENCE: [[f64; 3]; 2] = [[1.0, 1.0, 1.0], [1.0, 4.0, 5.0]];
const TANGENT: [f64; 3] = [0.0, 0.6, 0.8];
const BULK_MODULUS: f64 = 13.0;
const SHEAR_MODULUS: f64 = 3.0;

fn model() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(BULK_MODULUS),
        shear_modulus: Stress::pascals(SHEAR_MODULUS),
    }
}

fn area() -> Quantity<Area> {
    Area::square_meters(0.3)
}

fn element() -> Line<3> {
    (TensorRank1List::from(REFERENCE), area()).into()
}

fn deformed(stretch: f64, angle: f64) -> [[f64; 3]; 2] {
    let (sine, cosine) = angle.sin_cos();
    let turned = |c: [f64; 3]| {
        [
            cosine * c[0] - sine * c[1],
            sine * c[0] + cosine * c[1],
            c[2],
        ]
    };
    let (first, second) = (turned(REFERENCE[0]), turned(REFERENCE[1]));
    [
        first,
        from_fn(|k| first[k] + stretch * (second[k] - first[k])),
    ]
}

fn coordinates(array: [[f64; 3]; 2]) -> TensorRank1List<3, Current, 2, Length> {
    array.into()
}

#[test]
fn the_forces_on_the_two_nodes_are_equal_and_opposite() -> Result<(), AssertionError> {
    let forces = element()
        .nodal_forces(&model(), &coordinates(deformed(1.3, 0.7)))
        .unwrap();
    (0..3).try_for_each(|k| {
        Assert::within(1e-12)
            .eq_within_tols(forces[0][k] + forces[1][k], &Quantity::<Force>::new(0.0))
    })
}

#[test]
fn the_stiffnesses_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
    let step = 1e-6;
    let base = coordinates(deformed(1.3, 0.7));
    let stiffnesses = element().nodal_stiffnesses(&model(), &base).unwrap();
    (0..2).try_for_each(|node| {
        (0..3).try_for_each(|direction| {
            let moved = |sign: f64| {
                let mut moved = base.clone();
                moved[node][direction] += Length::meters(sign * step);
                element().nodal_forces(&model(), &moved).unwrap()
            };
            let (forward, backward) = (moved(1.0), moved(-1.0));
            (0..2).try_for_each(|a| {
                (0..3).try_for_each(|m| {
                    Assert::within(1e-6).eq_within_tols(
                        stiffnesses[a][node][m][direction],
                        &((forward[a][m] - backward[a][m]) / Length::meters(2.0 * step)),
                    )
                })
            })
        })
    })
}

#[test]
fn a_small_strain_along_the_curve_has_the_constrained_modulus_and_not_youngs()
-> Result<(), AssertionError> {
    let strain = 1e-6;
    let forces = element()
        .nodal_forces(&model(), &coordinates(deformed(1.0 + strain, 0.0)))
        .unwrap();
    let along = (0..3)
        .map(|k| forces[1][k] * TANGENT[k])
        .sum::<Quantity<Force>>();
    let constrained = BULK_MODULUS + 4.0 / 3.0 * SHEAR_MODULUS;
    Assert {
        abs_tol: 1e-12,
        rel_tol: 1e-4,
        ..Default::default()
    }
    .eq_within_tols(along / area(), &Stress::pascals(constrained * strain))
}

#[test]
fn the_forces_turn_with_the_curve() -> Result<(), AssertionError> {
    let angle: f64 = 0.7;
    let (sine, cosine) = angle.sin_cos();
    let before = element()
        .nodal_forces(&model(), &coordinates(deformed(1.3, 0.0)))
        .unwrap();
    let after = element()
        .nodal_forces(&model(), &coordinates(deformed(1.3, angle)))
        .unwrap();
    (0..2).try_for_each(|a| {
        let turned = [
            cosine * before[a][0] - sine * before[a][1],
            sine * before[a][0] + cosine * before[a][1],
            before[a][2],
        ];
        (0..3).try_for_each(|k| Assert::within(1e-10).eq_within_tols(after[a][k], &turned[k]))
    })
}
