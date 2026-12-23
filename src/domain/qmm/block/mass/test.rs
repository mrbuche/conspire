use crate::{
    domain::qmm::test::cube,
    domain::{
        Model,
        qmm::{Discretization, Support, block::Block},
    },
    math::{
        Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
    units::Density,
};

const DENSITY: Quantity<Density> = Density::kilograms_per_cubic_meter(7.8e3);

fn within() -> Assert {
    Assert {
        abs_tol: 1e-9,
        rel_tol: 1e-9,
        ..Default::default()
    }
}

fn model() -> Model<Block<(), Quantity<Density>>, 3> {
    let support = |spacing, reach| Support {
        spacing: Quantity::new(spacing),
        reach,
    };
    let discretization =
        Discretization::new(&cube(8), support(0.4, 2.6), support(0.2, 3.6), 3, 1).unwrap();
    let coordinates = discretization.coordinates().clone();
    (
        Block::from(((), discretization)).with_density(DENSITY),
        coordinates,
    )
        .into()
}

#[test]
fn consistent_masses_sum_to_the_mass_of_the_body() -> Result<(), AssertionError> {
    let masses = model().nodal_masses();
    let total: Scalar = masses
        .iter()
        .flat_map(|row| row.entries().map(|(_, mass)| mass.value()))
        .sum();
    within().eq_within_tols(total, &DENSITY.value())
}

#[test]
fn consistent_masses_are_symmetric() -> Result<(), AssertionError> {
    let masses = model().nodal_masses();
    masses.iter().enumerate().try_for_each(|(a, row)| {
        row.entries()
            .try_for_each(|(b, mass)| within().eq_within_tols(mass.value(), &masses[b][a].value()))
    })
}

#[test]
fn lumped_masses_are_positive_and_sum_to_the_mass_of_the_body() -> Result<(), AssertionError> {
    let lumped = model().nodal_lumped_masses();
    assert!(lumped.iter().all(|mass| mass.value() > 0.0));
    let total: Scalar = lumped.iter().map(|mass| mass.value()).sum();
    within().eq_within_tols(total, &DENSITY.value())
}

#[test]
fn lumped_masses_scale_the_diagonal_of_the_consistent_masses() -> Result<(), AssertionError> {
    let model = model();
    let consistent = model.nodal_masses();
    let lumped = model.nodal_lumped_masses();
    let ratio = lumped[0].value() / consistent[0][0].value();
    assert!(ratio > 1.0);
    lumped.iter().enumerate().try_for_each(|(node, mass)| {
        within().eq_within_tols(mass.value() / consistent[node][node].value(), &ratio)
    })
}
