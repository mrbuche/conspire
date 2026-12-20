use super::{AveragedJacobianElement, Averaging, VolumeAverage};
use crate::{
    domain::item::solid::SolidItem,
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement,
        linear::{Hexahedron, Tetrahedron},
        planar::{Quadrilateral, Triangle},
    },
    math::{
        Current, Tensor, TensorRank1List,
        assert::{Assert, AssertionError},
    },
    mechanics::{DeformationGradient, DeformationGradientList, DeformationGradientRateList},
    units::{Length, Velocity},
};
use core::array::from_fn;

type Wrapped<E> = AveragedJacobianElement<E, VolumeAverage>;

fn hexahedron_coordinates() -> ElementNodalReferenceCoordinates<8> {
    [
        [0.0, 0.0, 0.0],
        [1.1, 0.0, 0.1],
        [1.0, 0.9, 0.0],
        [0.1, 1.0, 0.0],
        [0.0, 0.1, 1.2],
        [1.0, 0.0, 1.0],
        [1.2, 1.1, 0.9],
        [0.0, 1.0, 1.1],
    ]
    .into()
}

fn tetrahedron_coordinates() -> ElementNodalReferenceCoordinates<4> {
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.1, 0.0],
        [0.2, 1.0, 0.1],
        [0.1, 0.2, 1.3],
    ]
    .into()
}

fn is_the_wrapped_element<E, const G: usize, const M: usize, const N: usize, const P: usize>(
    inner: E,
) -> Result<(), AssertionError>
where
    E: FiniteElement<G, M, N, P>,
{
    let wrapped = Wrapped::from((inner.clone(), VolumeAverage));
    Assert::eq(wrapped.integration_weights(), inner.integration_weights())?;
    Assert::eq(
        FiniteElement::<G, M, N, P>::volume(&wrapped),
        &inner.volume(),
    )?;
    Assert::eq(Wrapped::<E>::integration_points(), E::integration_points())?;
    Assert::eq(Wrapped::<E>::parametric_weights(), E::parametric_weights())?;
    Assert::eq(
        Wrapped::<E>::shape_functions_at_integration_points(),
        E::shape_functions_at_integration_points(),
    )?;
    Assert::eq(
        Wrapped::<E>::shape_functions_gradients_at_integration_points(),
        E::shape_functions_gradients_at_integration_points(),
    )
}

#[test]
fn hexahedron_is_the_wrapped_element() -> Result<(), AssertionError> {
    is_the_wrapped_element::<_, 8, 3, 8, 8>(Hexahedron::from(hexahedron_coordinates()))
}

#[test]
fn tetrahedron_is_the_wrapped_element() -> Result<(), AssertionError> {
    is_the_wrapped_element::<_, 1, 3, 4, 4>(Tetrahedron::<1>::from(tetrahedron_coordinates()))
}

#[test]
fn quadrilateral_is_the_wrapped_element() -> Result<(), AssertionError> {
    is_the_wrapped_element::<_, 4, 2, 4, 4>(Quadrilateral::from((
        [[0.0, 0.0], [1.1, 0.1], [1.0, 0.9], [0.1, 1.0]].into(),
        Length::meters(0.3),
    )))
}

#[test]
fn triangle_is_the_wrapped_element() -> Result<(), AssertionError> {
    is_the_wrapped_element::<_, 1, 2, 3, 3>(Triangle::from((
        [[0.0, 0.0], [1.0, 0.1], [0.2, 1.0]].into(),
        Length::meters(0.3),
    )))
}

#[test]
fn a_wrapped_element_is_made_from_the_coordinates_of_the_element() -> Result<(), AssertionError> {
    let wrapped = Wrapped::<Hexahedron>::from(hexahedron_coordinates());
    Assert::eq(
        wrapped.integration_weights(),
        Hexahedron::from(hexahedron_coordinates()).integration_weights(),
    )
}

#[test]
fn averaging_takes_no_memory() {
    assert_eq!(size_of::<Wrapped<Hexahedron>>(), size_of::<Hexahedron>());
}

#[test]
fn debug_shows_the_wrapped_element() {
    let shown = format!(
        "{:?}",
        Wrapped::<Hexahedron>::from(hexahedron_coordinates())
    );
    assert!(shown.contains("LinearHexahedron"), "{shown}");
    assert!(shown.contains("VolumeAverage"), "{shown}");
}

pub(super) const HEXAHEDRON: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.1, 0.0, 0.1],
    [1.0, 0.9, 0.0],
    [0.1, 1.0, 0.0],
    [0.0, 0.1, 1.2],
    [1.0, 0.0, 1.0],
    [1.2, 1.1, 0.9],
    [0.0, 1.0, 1.1],
];

pub(super) const QUADRILATERAL: [[f64; 2]; 4] = [[0.0, 0.0], [1.1, 0.1], [1.0, 0.9], [0.1, 1.0]];

pub(super) fn pushed<const D: usize, const N: usize>(coordinates: [[f64; D]; N]) -> [[f64; D]; N] {
    coordinates.map(|x| from_fn(|i| x[i] + 0.1 * x[(i + 1) % D] * x[(i + 1) % D]))
}

pub(super) fn stretched<const D: usize, const N: usize>(
    coordinates: [[f64; D]; N],
) -> [[f64; D]; N] {
    coordinates.map(|x| from_fn(|i| 1.2 * x[i] + 0.1 * x[(i + 1) % D]))
}

fn jacobian(deformation_gradient: &DeformationGradient) -> f64 {
    deformation_gradient.determinant()
}

#[test]
fn the_coefficients_of_the_volume_average_are_the_shares_of_the_volume()
-> Result<(), AssertionError> {
    let element = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let weights = element.integration_weights();
    let volume = FiniteElement::<8, 3, 8, 8>::volume(&element);
    let coefficients = VolumeAverage.coefficients(weights);
    Assert::default().eq_within_tols(coefficients.iter().map(|c| c.value()).sum::<f64>(), &1.0)?;
    coefficients
        .iter()
        .zip(weights)
        .try_for_each(|(coefficient, weight)| {
            Assert::default().eq_within_tols(coefficient.value(), &(weight / volume).value())
        })?;
    assert!(
        coefficients
            .iter()
            .any(|c| (c.value() - 1.0 / 8.0).abs() > 1e-3)
    );
    Ok(())
}

#[test]
fn the_coefficient_of_a_single_point_is_one() -> Result<(), AssertionError> {
    let element = Tetrahedron::<1>::from(ElementNodalReferenceCoordinates::from([
        [0.0; 3],
        [1.0, 0.1, 0.0],
        [0.2, 1.0, 0.1],
        [0.1, 0.2, 1.3],
    ]));
    Assert::default().eq_within_tols(
        VolumeAverage.coefficients(element.integration_weights())[0].value(),
        &1.0,
    )
}

#[test]
fn the_deformation_gradients_of_a_hexahedron_share_the_ratio_of_the_volumes()
-> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let current = pushed(HEXAHEDRON);
    let ratio = FiniteElement::<8, 3, 8, 8>::volume(&Hexahedron::from(
        ElementNodalReferenceCoordinates::from(current),
    )) / FiniteElement::<8, 3, 8, 8>::volume(&reference);
    let wrapped = Wrapped::from((reference.clone(), VolumeAverage));
    let own = reference.deformation_gradients(&current.into());
    let shared = wrapped.deformation_gradients(&current.into());
    assert!(
        own.iter()
            .any(|f| (jacobian(f) - ratio.value()).abs() > 1e-3)
    );
    shared
        .iter()
        .try_for_each(|f| Assert::default().eq_within_tols(jacobian(f), &ratio.value()))
}

#[test]
fn the_deformation_at_a_point_is_only_rescaled() -> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let current = pushed(HEXAHEDRON);
    let wrapped = Wrapped::from((reference.clone(), VolumeAverage));
    let own = reference.deformation_gradients(&current.into());
    wrapped
        .deformation_gradients(&current.into())
        .iter()
        .zip(&own)
        .try_for_each(|(shared, own)| {
            let scale = (jacobian(shared) / jacobian(own)).powf(1.0 / 3.0);
            Assert::default().eq_within_tols(shared, &(own * scale))
        })
}

#[test]
fn an_affine_deformation_is_not_changed() -> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let current = stretched(HEXAHEDRON);
    let wrapped = Wrapped::from((reference.clone(), VolumeAverage));
    wrapped
        .deformation_gradients(&current.into())
        .iter()
        .zip(&reference.deformation_gradients(&current.into()))
        .try_for_each(|(shared, own)| Assert::default().eq_within_tols(shared, own))
}

#[test]
fn an_element_with_one_point_is_not_changed() -> Result<(), AssertionError> {
    let reference = Tetrahedron::<1>::from(ElementNodalReferenceCoordinates::from([
        [0.0; 3],
        [1.0, 0.1, 0.0],
        [0.2, 1.0, 0.1],
        [0.1, 0.2, 1.3],
    ]));
    let current = pushed([[0.0; 3], [1.0, 0.1, 0.0], [0.2, 1.0, 0.1], [0.1, 0.2, 1.3]]);
    Assert::eq(
        Wrapped::from((reference.clone(), VolumeAverage)).deformation_gradients(&current.into()),
        &reference.deformation_gradients(&current.into()),
    )
}

fn moved<const D: usize, const N: usize>(
    coordinates: [[f64; D]; N],
    velocities: [[f64; D]; N],
    time: f64,
) -> [[f64; D]; N] {
    from_fn(|a| from_fn(|i| coordinates[a][i] + time * velocities[a][i]))
}

fn flowing<const D: usize, const N: usize>(coordinates: [[f64; D]; N]) -> [[f64; D]; N] {
    coordinates
        .map(|x| from_fn(|i| 0.3 * x[(i + 1) % D] - 0.2 * x[i] * x[(i + 1) % D] * x[(i + 1) % D]))
}

pub(super) fn within(tolerance: f64) -> Assert {
    Assert {
        abs_tol: tolerance,
        rel_tol: tolerance,
        ..Default::default()
    }
}

fn are_the_time_derivatives<E, const G: usize, const M: usize, const N: usize>(
    element: E,
    current: [[f64; M]; N],
) -> Result<(), AssertionError>
where
    E: FiniteElement<G, M, N, N>
        + SolidItem<
            Coordinates = TensorRank1List<M, Current, N, Length>,
            Velocities = TensorRank1List<M, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
{
    let velocities = flowing(current);
    let wrapped = Wrapped::from((element, VolumeAverage));
    let step = 1e-6;
    let rates = wrapped.deformation_gradient_rates(&current.into(), &velocities.into());
    let forward = wrapped.deformation_gradients(&moved(current, velocities, step).into());
    let backward = wrapped.deformation_gradients(&moved(current, velocities, -step).into());
    forward
        .iter()
        .zip(&backward)
        .zip(&rates)
        .try_for_each(|((forward, backward), rate)| {
            (0..3).try_for_each(|i| {
                (0..3).try_for_each(|j| {
                    within(1e-7).eq_within_tols(
                        rate[i][j].value(),
                        &((forward[i][j].value() - backward[i][j].value()) / (2.0 * step)),
                    )
                })
            })
        })
}

#[test]
fn the_rates_of_a_hexahedron_are_the_derivatives_of_its_deformation_gradients()
-> Result<(), AssertionError> {
    are_the_time_derivatives::<_, 8, 3, 8>(
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        pushed(HEXAHEDRON),
    )
}

#[test]
fn the_rates_of_a_quadrilateral_are_the_derivatives_of_its_deformation_gradients()
-> Result<(), AssertionError> {
    are_the_time_derivatives::<_, 4, 2, 4>(
        Quadrilateral::from((QUADRILATERAL.into(), Length::meters(0.3))),
        pushed(QUADRILATERAL),
    )
}

#[test]
fn the_rates_of_an_element_that_is_deformed_alike_at_its_points_are_not_changed()
-> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let current = stretched(HEXAHEDRON);
    let velocities = current.map(|x| x.map(|c| 0.3 * c - 0.1));
    let wrapped = Wrapped::from((reference.clone(), VolumeAverage));
    wrapped
        .deformation_gradient_rates(&current.into(), &velocities.into())
        .iter()
        .zip(&reference.deformation_gradient_rates(&current.into(), &velocities.into()))
        .try_for_each(|(shared, own)| within(1e-12).eq_within_tols(shared, own))
}

#[test]
fn the_rates_of_an_element_with_one_point_are_not_changed() -> Result<(), AssertionError> {
    let nodes = [[0.0; 3], [1.0, 0.1, 0.0], [0.2, 1.0, 0.1], [0.1, 0.2, 1.3]];
    let reference = Tetrahedron::<1>::from(ElementNodalReferenceCoordinates::from(nodes));
    let current = pushed(nodes);
    let velocities = flowing(nodes);
    Assert::eq(
        Wrapped::from((reference.clone(), VolumeAverage))
            .deformation_gradient_rates(&current.into(), &velocities.into()),
        reference.deformation_gradient_rates(&current.into(), &velocities.into()),
    )
}

#[test]
fn the_deformation_gradients_of_a_quadrilateral_share_the_ratio_of_the_areas()
-> Result<(), AssertionError> {
    let thickness = Length::meters(0.3);
    let reference = Quadrilateral::from((QUADRILATERAL.into(), thickness));
    let current = pushed(QUADRILATERAL);
    let ratio =
        FiniteElement::<4, 2, 4, 4>::volume(&Quadrilateral::from((current.into(), thickness)))
            / FiniteElement::<4, 2, 4, 4>::volume(&reference);
    let wrapped = Wrapped::from((reference.clone(), VolumeAverage));
    let own = reference.deformation_gradients(&current.into());
    let shared = wrapped.deformation_gradients(&current.into());
    assert!(
        own.iter()
            .any(|f| (jacobian(f) - ratio.value()).abs() > 1e-3)
    );
    shared.iter().zip(&own).try_for_each(|(shared, own)| {
        Assert::default().eq_within_tols(jacobian(shared), &ratio.value())?;
        Assert::eq(shared[2][2].value(), &1.0)?;
        [[0, 2], [1, 2], [2, 0], [2, 1]]
            .iter()
            .try_for_each(|&[i, j]| Assert::eq(shared[i][j].value(), &0.0))?;
        let scale = (jacobian(shared) / jacobian(own)).sqrt();
        Assert::default().eq_within_tols(shared[0][0].value(), &(scale * own[0][0].value()))
    })
}
