use super::*;
use crate::{
    fem::element::curve::linear::Line,
    math::{
        Reference,
        assert::{Assert, AssertionError},
    },
};

fn coordinates(array: [[f64; 2]; 2]) -> TensorRank1List<2, Current, 2, Length> {
    array.into()
}

fn forces(array: [[f64; 2]; 2]) -> TensorRank1List<2, Current, 2, ForcePerLength> {
    array.into()
}

fn pressure() -> Quantity<Stress> {
    Quantity::new(2.0)
}

#[test]
fn a_pressure_on_the_lower_side_of_a_body_pushes_it_up() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        Line::<2>::pressure_forces(&coordinates([[0.0, 0.0], [1.0, 0.0]]), pressure()),
        &forces([[0.0, 1.0], [0.0, 1.0]]),
    )
}

#[test]
fn a_pressure_has_the_force_of_the_pressure_across_the_curve() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        Line::<2>::pressure_forces(&coordinates([[1.0, 1.0], [4.0, 5.0]]), pressure()),
        &forces([[-4.0, 3.0], [-4.0, 3.0]]),
    )
}

#[test]
fn a_pressure_pushes_the_other_way_when_the_nodes_are_in_the_other_order()
-> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        Line::<2>::pressure_forces(&coordinates([[4.0, 5.0], [1.0, 1.0]]), pressure()),
        &forces([[4.0, -3.0], [4.0, -3.0]]),
    )
}

#[test]
fn the_stiffnesses_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
    let step = 1e-6;
    let base = [[1.0, 1.0], [4.0, 5.0]];
    let stiffnesses = Line::<2>::pressure_stiffnesses(pressure());
    (0..2).try_for_each(|node| {
        (0..2).try_for_each(|direction| {
            let moved = |sign: f64| {
                let mut moved = base;
                moved[node][direction] += sign * step;
                Line::<2>::pressure_forces(&coordinates(moved), pressure())
            };
            let (forward, backward) = (moved(1.0), moved(-1.0));
            (0..2).try_for_each(|a| {
                (0..2).try_for_each(|i| {
                    Assert::within(1e-8).eq_within_tols(
                        stiffnesses[a][node][i][direction],
                        &((forward[a][i] - backward[a][i]) / Quantity::<Length>::new(2.0 * step)),
                    )
                })
            })
        })
    })
}

#[test]
fn a_traction_gives_half_of_its_force_over_the_length_to_each_node() -> Result<(), AssertionError> {
    let traction = TensorRank1::<2, Current, Stress>::from([1.0, 2.0]);
    let reference = TensorRank1List::<2, Reference, 2, Length>::from([[1.0, 1.0], [4.0, 5.0]]);
    Assert::default().eq_within_tols(
        Line::<2>::traction_forces(&reference, &traction),
        &forces([[2.5, 5.0], [2.5, 5.0]]),
    )
}
