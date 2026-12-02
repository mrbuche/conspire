use super::{
    diffusive_time_scale_from_eigenvalue, eigenvalues_below, largest_eigenvalue,
    time_scale_exceeds, time_scale_from_eigenvalue,
};
use crate::{
    math::{Quantity, Scalar},
    units::{ForcePerLength, Mass, Rate, RateSquared, Time},
};

fn springs(entries: &'static [Scalar]) -> impl Fn(usize, usize) -> Quantity<ForcePerLength> {
    move |row, column| Quantity::new(if row == column { entries[row] } else { 0.0 })
}

fn masses(values: &[Scalar]) -> Vec<Quantity<Mass>> {
    values.iter().map(|&value| Quantity::new(value)).collect()
}

fn rate_squared(value: Scalar) -> Quantity<RateSquared> {
    Quantity::new(value)
}

#[test]
fn brackets_the_eigenvalues_of_a_diagonal_pair() {
    let stiffness = springs(&[1.0, 4.0, 9.0]);
    let masses = masses(&[1.0; 3]);
    assert!(eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(9.01)
    ));
    assert!(eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(100.0)
    ));
    assert!(!eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(8.99)
    ));
    assert!(!eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(4.0)
    ));
    assert!(!eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(0.5)
    ));
}

#[test]
fn accounts_for_the_masses() {
    let stiffness = springs(&[1.0, 4.0, 9.0]);
    let masses = masses(&[1.0, 2.0, 9.0]);
    assert!(eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(2.01)
    ));
    assert!(!eigenvalues_below(
        3,
        &stiffness,
        &masses,
        rate_squared(1.99)
    ));
}

#[test]
fn brackets_a_coupled_pair() {
    let stiffness = |row: usize, column: usize| -> Quantity<ForcePerLength> {
        Quantity::new(if row == column { 2.0 } else { -1.0 })
    };
    let masses = masses(&[1.0, 2.0]);
    let largest = (3.0 + 3.0_f64.sqrt()) / 2.0;
    assert!(eigenvalues_below(
        2,
        stiffness,
        &masses,
        rate_squared(largest * 1.001)
    ));
    assert!(!eigenvalues_below(
        2,
        stiffness,
        &masses,
        rate_squared(largest * 0.999)
    ));
}

#[test]
fn agrees_with_the_power_iteration() {
    let size = 12;
    let stiffness = |row: usize, column: usize| -> Quantity<ForcePerLength> {
        Quantity::new(
            (0..size)
                .map(|k| {
                    let factor = |index: usize| ((index * 7 + k * 13 + 3) % 11) as Scalar - 5.0;
                    factor(row) * factor(column)
                })
                .sum::<Scalar>()
                + if row == column {
                    0.5 * (row as Scalar + 1.0)
                } else {
                    0.0
                },
        )
    };
    let masses = masses(
        &(0..size)
            .map(|index| 1.0 + 0.3 * index as Scalar)
            .collect::<Vec<_>>(),
    );
    let largest: Quantity<RateSquared> = largest_eigenvalue(size, stiffness, &masses);
    assert!(eigenvalues_below(size, stiffness, &masses, largest * 1.001));
    assert!(!eigenvalues_below(
        size,
        stiffness,
        &masses,
        largest * 0.999
    ));
}

#[test]
fn compares_a_time_scale() {
    let stiffness = springs(&[1.0, 4.0, 9.0]);
    let masses = masses(&[1.0; 3]);
    assert!(time_scale_exceeds(
        3,
        &stiffness,
        &masses,
        Time::seconds(0.33)
    ));
    assert!(!time_scale_exceeds(
        3,
        &stiffness,
        &masses,
        Time::seconds(0.34)
    ));
}

#[test]
fn the_eigenvalue_has_the_unit_of_the_stiffness_per_mass() {
    let eigenvalue: Quantity<RateSquared> =
        largest_eigenvalue(3, springs(&[1.0, 4.0, 9.0]), &masses(&[1.0; 3]));
    assert!((eigenvalue.value() - 9.0).abs() < 1e-8);
}

#[test]
fn the_time_scale_is_the_reciprocal_root_of_the_eigenvalue() {
    assert!((time_scale_from_eigenvalue(rate_squared(4.0)).value() - 0.5).abs() < 1e-14);
    assert!(time_scale_from_eigenvalue(rate_squared(0.0)).value() == Scalar::INFINITY);
}

#[test]
fn the_diffusive_time_scale_is_the_reciprocal_of_the_eigenvalue() {
    assert!(
        (diffusive_time_scale_from_eigenvalue(Quantity::<Rate>::new(4.0)).value() - 0.25).abs()
            < 1e-14
    );
    assert!(
        diffusive_time_scale_from_eigenvalue(Quantity::<Rate>::new(-1.0)).value()
            == Scalar::INFINITY
    );
}
