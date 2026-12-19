use super::*;
use crate::{
    fem::element::curve::linear::Line,
    math::{
        Quantity, TensorRank1List,
        assert::{Assert, AssertionError},
    },
    units::{Area, Length, Time, Velocity},
};
use core::array::from_fn;

const REFERENCE: [[f64; 3]; 2] = [[1.0, 1.0, 1.0], [1.0, 4.0, 5.0]];
const TANGENT: [f64; 3] = [0.0, 0.6, 0.8];
const ANGLE: f64 = 0.4;
const STRETCH: f64 = 1.5;

fn element() -> Line<3> {
    (
        TensorRank1List::<3, Reference, 2, Length>::from(REFERENCE),
        Quantity::<Area>::new(0.3),
    )
        .into()
}

fn turned(coordinate: [f64; 3]) -> [f64; 3] {
    let (sine, cosine) = ANGLE.sin_cos();
    [
        cosine * coordinate[0] - sine * coordinate[1],
        sine * coordinate[0] + cosine * coordinate[1],
        coordinate[2],
    ]
}

fn deformed(stretch: f64, turn: bool) -> [[f64; 3]; 2] {
    let place = |coordinate: [f64; 3]| if turn { turned(coordinate) } else { coordinate };
    let first = place(REFERENCE[0]);
    let second = place(REFERENCE[1]);
    [
        first,
        [
            first[0] + stretch * (second[0] - first[0]),
            first[1] + stretch * (second[1] - first[1]),
            first[2] + stretch * (second[2] - first[2]),
        ],
    ]
}

fn gradient(coordinates: [[f64; 3]; 2]) -> DeformationGradient {
    element().deformation_gradients(&TensorRank1List::<3, Current, 2, Length>::from(coordinates))[0]
        .clone()
}

fn turned_tangent() -> [f64; 3] {
    turned(TANGENT)
}

#[test]
fn the_reference_configuration_has_no_deformation() -> Result<(), AssertionError> {
    Assert::within(1e-12).eq_within_tols(
        gradient(REFERENCE),
        &DeformationGradient::from([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
}

#[test]
fn a_stretch_along_the_curve_is_a_stretch_of_that_direction_alone() -> Result<(), AssertionError> {
    let excess = STRETCH - 1.0;
    let projector = |k: usize, l: usize| excess * TANGENT[k] * TANGENT[l];
    let expected: [[f64; 3]; 3] =
        from_fn(|k| from_fn(|l| projector(k, l) + if k == l { 1.0 } else { 0.0 }));
    Assert::within(1e-12).eq_within_tols(
        gradient(deformed(STRETCH, false)),
        &DeformationGradient::from(expected),
    )
}

#[test]
fn the_gradient_takes_the_tangent_to_the_stretched_tangent() -> Result<(), AssertionError> {
    let f = gradient(deformed(STRETCH, true));
    let t = turned_tangent();
    (0..3).try_for_each(|k| {
        let mapped = (0..3).map(|l| f[k][l] * TANGENT[l]).sum::<Quantity>();
        Assert::within(1e-12).eq_within_tols(mapped, &Quantity::from(STRETCH * t[k]))
    })
}

#[test]
fn the_gradient_does_not_stretch_what_is_across_the_curve() -> Result<(), AssertionError> {
    let f = gradient(deformed(STRETCH, true));
    let t = turned_tangent();
    [[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.6, 0.64, -0.48]]
        .into_iter()
        .try_for_each(|v| {
            let mapped: [Quantity; 3] =
                from_fn(|k| (0..3).map(|l| f[k][l] * v[l]).sum::<Quantity>());
            let norm_squared = mapped.iter().map(|m| *m * *m).sum::<Quantity>();
            let along = mapped.iter().zip(t).map(|(m, t)| *m * t).sum::<Quantity>();
            let expected = v.iter().map(|v| v * v).sum::<f64>();
            Assert::within(1e-12).eq_within_tols(norm_squared, &Quantity::from(expected))?;
            Assert::within(1e-12).eq_within_tols(along, &Quantity::from(0.0))
        })
}

#[test]
fn a_turn_without_a_stretch_is_a_rotation() -> Result<(), AssertionError> {
    let f = gradient(deformed(1.0, true));
    (0..3).try_for_each(|l| {
        (0..3).try_for_each(|m| {
            let entry = (0..3).map(|k| f[k][l] * f[k][m]).sum::<Quantity>();
            Assert::within(1e-12)
                .eq_within_tols(entry, &Quantity::from(if l == m { 1.0 } else { 0.0 }))
        })
    })
}

#[test]
fn the_rate_is_the_derivative_of_the_gradient() -> Result<(), AssertionError> {
    let step = 1e-6;
    let base = deformed(STRETCH, true);
    let velocities: [[f64; 3]; 2] = [[0.1, -0.2, 0.05], [0.3, 0.1, -0.25]];
    let moved = |sign: f64| {
        gradient(from_fn(|a| {
            from_fn(|k| base[a][k] + sign * step * velocities[a][k])
        }))
    };
    let (forward, backward) = (moved(1.0), moved(-1.0));
    let rate = element().deformation_gradient_rates(
        &TensorRank1List::<3, Current, 2, Length>::from(base),
        &TensorRank1List::<3, Current, 2, Velocity>::from(velocities),
    )[0]
    .clone();
    (0..3).try_for_each(|k| {
        (0..3).try_for_each(|l| {
            Assert::within(1e-7).eq_within_tols(
                rate[k][l] * Time::seconds(1.0),
                &((forward[k][l] - backward[k][l]) / (2.0 * step)),
            )
        })
    })
}
