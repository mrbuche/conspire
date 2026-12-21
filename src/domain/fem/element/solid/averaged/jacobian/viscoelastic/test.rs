use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::hyperviscous::Newtonian,
        solid::{PlaneStrain, elastic::AlmansiHamelEulerian, viscoelastic::Viscoelastic},
    },
    domain::item::solid::{SolidItem, elastic::ElasticItem, viscoelastic::ViscoelasticItem},
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement,
        linear::{Hexahedron, Tetrahedron},
        planar::Quadrilateral,
        solid::averaged::jacobian::{AveragedJacobianElement, VolumeAverage},
    },
    math::{
        Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Length, Stress, Viscosity},
};
use core::array::from_fn;

type Wrapped<E> = AveragedJacobianElement<E, VolumeAverage>;

const HEXAHEDRON: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.1, 0.0, 0.1],
    [1.0, 0.9, 0.0],
    [0.1, 1.0, 0.0],
    [0.0, 0.1, 1.2],
    [1.0, 0.0, 1.0],
    [1.2, 1.1, 0.9],
    [0.0, 1.0, 1.1],
];
const TETRAHEDRON: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.1, 0.0],
    [0.2, 1.0, 0.1],
    [0.1, 0.2, 1.3],
];
const QUADRILATERAL: [[f64; 2]; 4] = [[0.0, 0.0], [1.1, 0.1], [1.0, 0.9], [0.1, 1.0]];

fn elastic() -> AlmansiHamelEulerian {
    AlmansiHamelEulerian {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn model() -> Canonical<AlmansiHamelEulerian, Newtonian> {
    Canonical::from((
        elastic(),
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    ))
}

fn pushed<const D: usize, const N: usize>(coordinates: [[f64; D]; N]) -> [[f64; D]; N] {
    coordinates.map(|x| from_fn(|i| x[i] + 0.1 * x[(i + 1) % D] * x[(i + 1) % D]))
}

fn velocities<const D: usize, const N: usize>(coordinates: [[f64; D]; N]) -> [[f64; D]; N] {
    coordinates.map(|x| from_fn(|i| 0.3 * x[(i + 1) % D] - 0.2 * x[i] * x[(i + 2) % D] + 0.1))
}

macro_rules! the_forces_are_the_power_of_the_stress {
    ($wrapped:expr, $model:expr, $coordinates:expr, $velocities:expr, $D:expr, $N:expr) => {{
        let (wrapped, model) = ($wrapped, $model);
        let (coordinates, velocities) = ($coordinates.into(), $velocities.into());
        let forces =
            ViscoelasticItem::nodal_forces(&wrapped, &model, &coordinates, &velocities).unwrap();
        let stresses = wrapped
            .deformation_gradients(&coordinates)
            .iter()
            .zip(
                wrapped
                    .deformation_gradient_rates(&coordinates, &velocities)
                    .iter(),
            )
            .map(|(deformation_gradient, deformation_gradient_rate)| {
                model
                    .first_piola_kirchhoff_stress(deformation_gradient, deformation_gradient_rate)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        (0..$N).try_for_each(|node| {
            (0..$D).try_for_each(|axis| {
                let mut direction = [[0.0; $D]; $N];
                direction[node][axis] = 1.0;
                let rates = wrapped.deformation_gradient_rates(&coordinates, &direction.into());
                let power = wrapped
                    .integration_weights()
                    .iter()
                    .zip(stresses.iter().zip(rates.iter()))
                    .map(|(weight, (stress, rate))| {
                        weight.value()
                            * stress
                                .iter()
                                .zip(rate.iter())
                                .map(|(stress_i, rate_i)| {
                                    stress_i
                                        .iter()
                                        .zip(rate_i.iter())
                                        .map(|(stress_ij, rate_ij)| {
                                            stress_ij.value() * rate_ij.value()
                                        })
                                        .sum::<f64>()
                                })
                                .sum::<f64>()
                    })
                    .sum::<f64>();
                Assert::within(1e-10).eq_within_tols(forces[node][axis].value(), &power)
            })
        })
    }};
}

#[test]
fn the_forces_of_a_hexahedron_are_the_power_of_the_stress() -> Result<(), AssertionError> {
    let hexahedron = Wrapped::from((
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        VolumeAverage,
    ));
    the_forces_are_the_power_of_the_stress!(
        hexahedron,
        model(),
        pushed(HEXAHEDRON),
        velocities(HEXAHEDRON),
        3,
        8
    )
}

#[test]
fn the_forces_of_a_quadrilateral_are_the_power_of_the_stress() -> Result<(), AssertionError> {
    let quadrilateral = Wrapped::from((
        Quadrilateral::from((
            ElementNodalReferenceCoordinates::from(QUADRILATERAL),
            Length::meters(0.3),
        )),
        VolumeAverage,
    ));
    the_forces_are_the_power_of_the_stress!(
        quadrilateral,
        PlaneStrain(model()),
        pushed(QUADRILATERAL),
        velocities(QUADRILATERAL),
        2,
        4
    )
}

#[test]
fn the_forces_at_zero_velocity_are_the_forces_of_the_elastic_model() -> Result<(), AssertionError> {
    let hexahedron = Wrapped::from((
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        VolumeAverage,
    ));
    let coordinates = pushed(HEXAHEDRON).into();
    let viscous =
        ViscoelasticItem::nodal_forces(&hexahedron, &model(), &coordinates, &[[0.0; 3]; 8].into())
            .unwrap();
    let elastic = ElasticItem::nodal_forces(&hexahedron, &elastic(), &coordinates).unwrap();
    Assert::within(1e-12).eq_within_tols(&viscous, &elastic)
}

#[test]
fn the_forces_of_one_point_are_the_forces_of_the_element_that_is_wrapped()
-> Result<(), AssertionError> {
    let tetrahedron = Tetrahedron::<1>::from(ElementNodalReferenceCoordinates::from(TETRAHEDRON));
    let wrapped = Wrapped::from((tetrahedron.clone(), VolumeAverage));
    let (coordinates, velocities) = (pushed(TETRAHEDRON).into(), velocities(TETRAHEDRON).into());
    let forces =
        ViscoelasticItem::nodal_forces(&wrapped, &model(), &coordinates, &velocities).unwrap();
    let plain_forces =
        ViscoelasticItem::nodal_forces(&tetrahedron, &model(), &coordinates, &velocities).unwrap();
    Assert::within(1e-12).eq_within_tols(&forces, &plain_forces)
}

const STEP: f64 = 1e-6;

macro_rules! the_stiffnesses_and_dampings_are_the_derivatives_of_the_forces {
    ($wrapped:expr, $model:expr, $coordinates:expr, $velocities:expr, $D:expr, $N:expr) => {{
        let (wrapped, model) = ($wrapped, $model);
        let coordinates: [[f64; $D]; $N] = $coordinates;
        let velocities: [[f64; $D]; $N] = $velocities;
        let forces = |coordinates: [[f64; $D]; $N], velocities: [[f64; $D]; $N]| {
            ViscoelasticItem::nodal_forces(
                &wrapped,
                &model,
                &coordinates.into(),
                &velocities.into(),
            )
            .unwrap()
        };
        let stiffnesses = ViscoelasticItem::nodal_stiffnesses(
            &wrapped,
            &model,
            &coordinates.into(),
            &velocities.into(),
        )
        .unwrap();
        let dampings = ViscoelasticItem::nodal_dampings(
            &wrapped,
            &model,
            &coordinates.into(),
            &velocities.into(),
        )
        .unwrap();
        (0..$N).try_for_each(|node_b| {
            (0..$D).try_for_each(|axis| {
                let moved = |by: f64| {
                    let mut moved = coordinates;
                    moved[node_b][axis] += by;
                    moved
                };
                let sped = |by: f64| {
                    let mut sped = velocities;
                    sped[node_b][axis] += by;
                    sped
                };
                let (moved_plus, moved_minus) = (
                    forces(moved(STEP), velocities),
                    forces(moved(-STEP), velocities),
                );
                let (sped_plus, sped_minus) = (
                    forces(coordinates, sped(STEP)),
                    forces(coordinates, sped(-STEP)),
                );
                (0..$N).try_for_each(|node_a| {
                    (0..$D).try_for_each(|i| {
                        Assert::within(1e-6).eq_within_tols(
                            stiffnesses[node_a][node_b][i][axis].value(),
                            &((moved_plus[node_a][i].value() - moved_minus[node_a][i].value())
                                / (2.0 * STEP)),
                        )?;
                        Assert::within(1e-6).eq_within_tols(
                            dampings[node_a][node_b][i][axis].value(),
                            &((sped_plus[node_a][i].value() - sped_minus[node_a][i].value())
                                / (2.0 * STEP)),
                        )
                    })
                })
            })
        })
    }};
}

#[test]
fn the_stiffnesses_and_dampings_of_a_hexahedron_are_the_derivatives_of_the_forces()
-> Result<(), AssertionError> {
    let hexahedron = Wrapped::from((
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        VolumeAverage,
    ));
    the_stiffnesses_and_dampings_are_the_derivatives_of_the_forces!(
        hexahedron,
        model(),
        pushed(HEXAHEDRON),
        velocities(HEXAHEDRON),
        3,
        8
    )
}

#[test]
fn the_stiffnesses_and_dampings_of_a_quadrilateral_are_the_derivatives_of_the_forces()
-> Result<(), AssertionError> {
    let quadrilateral = Wrapped::from((
        Quadrilateral::from((
            ElementNodalReferenceCoordinates::from(QUADRILATERAL),
            Length::meters(0.3),
        )),
        VolumeAverage,
    ));
    the_stiffnesses_and_dampings_are_the_derivatives_of_the_forces!(
        quadrilateral,
        PlaneStrain(model()),
        pushed(QUADRILATERAL),
        velocities(QUADRILATERAL),
        2,
        4
    )
}

#[test]
fn the_stiffnesses_and_dampings_of_one_point_are_those_of_the_element_that_is_wrapped()
-> Result<(), AssertionError> {
    let tetrahedron = Tetrahedron::<1>::from(ElementNodalReferenceCoordinates::from(TETRAHEDRON));
    let wrapped = Wrapped::from((tetrahedron.clone(), VolumeAverage));
    let (coordinates, velocities) = (pushed(TETRAHEDRON).into(), velocities(TETRAHEDRON).into());
    let (stiffnesses, dampings) = (
        ViscoelasticItem::nodal_stiffnesses(&wrapped, &model(), &coordinates, &velocities).unwrap(),
        ViscoelasticItem::nodal_dampings(&wrapped, &model(), &coordinates, &velocities).unwrap(),
    );
    let (plain_stiffnesses, plain_dampings) = (
        ViscoelasticItem::nodal_stiffnesses(&tetrahedron, &model(), &coordinates, &velocities)
            .unwrap(),
        ViscoelasticItem::nodal_dampings(&tetrahedron, &model(), &coordinates, &velocities)
            .unwrap(),
    );
    Assert::within(1e-10).eq_within_tols(&stiffnesses, &plain_stiffnesses)?;
    Assert::within(1e-10).eq_within_tols(&dampings, &plain_dampings)
}
