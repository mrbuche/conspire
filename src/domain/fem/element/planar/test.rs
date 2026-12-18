use super::*;
use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::hyperviscous::Newtonian,
        solid::{PlaneStrain, hyperelastic::NeoHookean},
    },
    math::{
        Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Stress, Viscosity},
};

pub(super) const STEP: Scalar = 1e-6;

pub(super) fn triangle(thickness: f64) -> Triangle {
    (
        PlanarElementNodalReferenceCoordinates::<3>::from([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
        Quantity::new(thickness),
    )
        .into()
}

pub(super) fn quadrilateral(thickness: f64) -> Quadrilateral {
    (
        PlanarElementNodalReferenceCoordinates::<4>::from([
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [0.0, 1.0],
        ]),
        Quantity::new(thickness),
    )
        .into()
}

#[test]
fn the_volume_of_a_triangle_is_its_area_times_its_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(triangle(0.5).volume(), &Quantity::<Volume>::new(0.5))
}

#[test]
fn the_volume_of_a_quadrilateral_is_its_area_times_its_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(quadrilateral(0.25).volume(), &Quantity::<Volume>::new(0.5))
}

#[test]
fn the_volume_is_proportional_to_the_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(triangle(3.0).volume(), &(triangle(1.0).volume() * 3.0))?;
    Assert::default().eq_within_tols(
        quadrilateral(3.0).volume(),
        &(quadrilateral(1.0).volume() * 3.0),
    )
}

#[test]
fn the_gradient_vectors_do_not_depend_on_the_thickness() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        triangle(0.01).gradient_vectors(),
        triangle(100.0).gradient_vectors(),
    )?;
    Assert::default().eq_within_tols(
        quadrilateral(0.01).gradient_vectors(),
        quadrilateral(100.0).gradient_vectors(),
    )
}

#[test]
fn the_gradient_vectors_of_a_triangle_are_those_of_its_shape_functions()
-> Result<(), AssertionError> {
    let gradient_vectors = triangle(1.0);
    let found = &gradient_vectors.gradient_vectors()[0];
    [[-0.5, -1.0], [0.5, 0.0], [0.0, 1.0]]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| {
            (0..2).try_for_each(|axis| {
                Assert::default().eq_within_tols(found[node][axis].value(), &expected[axis])
            })
        })
}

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

pub(super) const TRIANGLE: [[Scalar; 2]; 3] = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]];
pub(super) const QUADRILATERAL: [[Scalar; 2]; 4] = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];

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

pub(super) type HyperviscoelasticMaterial = PlaneStrain<Canonical<NeoHookean, Newtonian>>;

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
