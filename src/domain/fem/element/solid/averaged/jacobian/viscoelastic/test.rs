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

#[test]
fn the_stiffnesses_and_dampings_are_not_available() {
    let hexahedron = Wrapped::from((
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        VolumeAverage,
    ));
    let (coordinates, velocities) = (pushed(HEXAHEDRON).into(), velocities(HEXAHEDRON).into());
    assert!(
        ViscoelasticItem::nodal_stiffnesses(&hexahedron, &model(), &coordinates, &velocities)
            .unwrap_err()
            .to_string()
            .contains("depends on the rates")
    );
    assert!(
        ViscoelasticItem::nodal_dampings(&hexahedron, &model(), &coordinates, &velocities).is_err()
    );
}
