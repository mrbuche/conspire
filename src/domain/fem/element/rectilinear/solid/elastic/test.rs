use super::*;
use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    fem::element::{
        curve::linear::Line,
        rectilinear::{Bar, RectilinearElementNodalReferenceCoordinates},
    },
    math::{
        Quantity, TensorRank1List,
        assert::{Assert, AssertionError},
    },
    mechanics::DeformationGradient,
    units::{Area, Force, Length, Stress},
};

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

fn bar() -> Bar {
    (
        RectilinearElementNodalReferenceCoordinates::from([[1.0], [4.0]]),
        area(),
    )
        .into()
}

fn stretched(stretch: f64) -> RectilinearElementNodalCoordinates<2> {
    [[1.0], [1.0 + 3.0 * stretch]].into()
}

#[test]
fn the_forces_are_the_stress_along_the_bar_times_its_area_and_opposite_on_the_nodes()
-> Result<(), AssertionError> {
    let stretch = 1.4;
    let forces = bar().nodal_forces(&model(), &stretched(stretch)).unwrap();
    let stress = model()
        .first_piola_kirchhoff_stress(&DeformationGradient::from([
            [stretch, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]))
        .unwrap()[0][0];
    Assert::default().eq_within_tols(forces[1][0], &(stress * area()))?;
    Assert::within(1e-12).eq_within_tols(forces[0][0] + forces[1][0], &Quantity::<Force>::new(0.0))
}

#[test]
fn the_stiffnesses_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
    let step = 1e-6;
    let base = stretched(1.4);
    let stiffnesses = bar().nodal_stiffnesses(&model(), &base).unwrap();
    (0..2).try_for_each(|node| {
        let moved = |sign: f64| {
            let mut moved = base.clone();
            moved[node][0] += Length::meters(sign * step);
            bar().nodal_forces(&model(), &moved).unwrap()
        };
        let (forward, backward) = (moved(1.0), moved(-1.0));
        (0..2).try_for_each(|a| {
            Assert::within(1e-6).eq_within_tols(
                stiffnesses[a][node][0][0],
                &((forward[a][0] - backward[a][0]) / Length::meters(2.0 * step)),
            )
        })
    })
}

#[test]
fn a_small_strain_has_the_constrained_modulus_and_not_youngs() -> Result<(), AssertionError> {
    let strain = 1e-6;
    let forces = bar()
        .nodal_forces(&model(), &stretched(1.0 + strain))
        .unwrap();
    Assert {
        abs_tol: 1e-12,
        rel_tol: 1e-4,
        ..Default::default()
    }
    .eq_within_tols(
        forces[1][0] / area() / strain,
        &Stress::pascals(BULK_MODULUS + 4.0 * SHEAR_MODULUS / 3.0),
    )
}

#[test]
fn it_is_a_cable_along_the_axis() -> Result<(), AssertionError> {
    let stretch = 1.4;
    let cable: Line<3> = (
        TensorRank1List::from([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]]),
        area(),
    )
        .into();
    let cable_coordinates = [[1.0, 0.0, 0.0], [1.0 + 3.0 * stretch, 0.0, 0.0]].into();
    let (forces, cable_forces) = (
        bar().nodal_forces(&model(), &stretched(stretch)).unwrap(),
        cable.nodal_forces(&model(), &cable_coordinates).unwrap(),
    );
    let (stiffnesses, cable_stiffnesses) = (
        bar()
            .nodal_stiffnesses(&model(), &stretched(stretch))
            .unwrap(),
        cable
            .nodal_stiffnesses(&model(), &cable_coordinates)
            .unwrap(),
    );
    (0..2).try_for_each(|a| {
        Assert::default().eq_within_tols(forces[a][0], &cable_forces[a][0])?;
        (0..2).try_for_each(|b| {
            Assert::default()
                .eq_within_tols(stiffnesses[a][b][0][0], &cable_stiffnesses[a][b][0][0])
        })
    })
}
