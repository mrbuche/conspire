use super::{AveragedJacobianElement, VolumeAverage};
use crate::{
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement,
        linear::{Hexahedron, Tetrahedron},
        planar::{Quadrilateral, Triangle},
    },
    math::assert::{Assert, AssertionError},
    units::Length,
};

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
