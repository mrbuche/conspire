use super::*;
use crate::{
    fem::element::{ElementNodalReferenceCoordinates, curve::CurveFiniteElement},
    math::{
        Current, Quantity, Reference, Tensor, TensorRank1List,
        assert::{Assert, AssertionError},
    },
    units::{Area, Dimensionless, Length, Rate, Velocity, Volume},
};

fn space() -> ElementNodalReferenceCoordinates<2> {
    [[1.0, 1.0, 1.0], [1.0, 4.0, 5.0]].into()
}

fn plane() -> ElementNodalReferenceCoordinates<2, 2> {
    [[1.0, 1.0], [4.0, 5.0]].into()
}

#[test]
fn the_volume_is_the_length_times_the_area() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        Line::<3>::from((space(), Quantity::<Area>::new(0.3))).volume(),
        &Quantity::<Volume>::new(1.5),
    )?;
    Assert::default().eq_within_tols(
        Line::<2>::from((plane(), Quantity::<Area>::new(0.3))).volume(),
        &Quantity::<Volume>::new(1.5),
    )
}

#[test]
fn each_node_has_half_of_the_length() -> Result<(), AssertionError> {
    Line::<3>::nodal_lengths(&space())
        .iter()
        .chain(Line::<2>::nodal_lengths(&plane()).iter())
        .try_for_each(|length| {
            Assert::default().eq_within_tols(length, &Quantity::<Length>::new(2.5))
        })
}

#[test]
fn the_tangent_is_the_unit_vector_along_the_line() -> Result<(), AssertionError> {
    let element = Line::<3>::from((space(), Quantity::<Area>::new(0.3)));
    Assert::default().eq_within_tols(
        element.reference_tangents(),
        &TensorRank1List::<3, Reference, 1>::from([[0.0, 0.6, 0.8]]),
    )?;
    let element = Line::<2>::from((plane(), Quantity::<Area>::new(0.3)));
    Assert::default().eq_within_tols(
        element.reference_tangents(),
        &TensorRank1List::<2, Reference, 1>::from([[0.6, 0.8]]),
    )
}

#[test]
fn the_gradients_of_the_coordinates_are_the_projector_onto_the_line() -> Result<(), AssertionError>
{
    let coordinates = space();
    let element = Line::<3>::from((coordinates.clone(), Quantity::<Area>::new(0.3)));
    let tangent = &element.reference_tangents()[0];
    element
        .gradient_vectors()
        .iter()
        .try_for_each(|gradient_vectors| {
            (0..3).try_for_each(|i| {
                (0..3).try_for_each(|j| {
                    let entry = coordinates
                        .iter()
                        .zip(gradient_vectors)
                        .map(|(coordinate, gradient_vector)| coordinate[i] * gradient_vector[j])
                        .sum::<Quantity<Dimensionless>>();
                    Assert::default().eq_within_tols(entry, &(tangent[i] * tangent[j]))
                })
            })
        })
}

#[test]
fn the_length_does_not_depend_on_the_area() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        Line::<3>::from((space(), Quantity::<Area>::new(3.0))).volume(),
        &(Line::<3>::from((space(), Quantity::<Area>::new(1.0))).volume() * 3.0),
    )?;
    Assert::default().eq_within_tols(
        Line::<3>::from((space(), Quantity::<Area>::new(0.01))).gradient_vectors(),
        Line::<3>::from((space(), Quantity::<Area>::new(100.0))).gradient_vectors(),
    )
}

fn current() -> TensorRank1List<3, Current, 2, Length> {
    [[1.0, 1.0, 1.0], [1.0, 4.0, 5.0]].into()
}

#[test]
fn the_tangent_gradients_are_the_derivatives_of_the_tangent() -> Result<(), AssertionError> {
    let step = 1e-6;
    let gradients = Line::<3>::tangent_gradients(&current());
    (0..2).try_for_each(|node| {
        (0..3).try_for_each(|direction| {
            let moved = |sign: f64| {
                let mut coordinates = current();
                coordinates[node][direction] += Length::meters(sign * step);
                Line::<3>::tangents(&coordinates)
            };
            let (forward, backward) = (moved(1.0), moved(-1.0));
            (0..3).try_for_each(|component| {
                let difference = (forward[0][component] - backward[0][component]) / (2.0 * step);
                Assert::within(1e-8).eq_within_tols(
                    gradients[0][node][direction][component] * Length::meters(1.0),
                    &difference,
                )
            })
        })
    })
}

#[test]
fn the_tangent_does_not_turn_when_a_node_moves_along_the_line() -> Result<(), AssertionError> {
    let along = TensorRank1List::<3, Current, 2, Length>::from([[0.0, 0.0, 0.0], [0.0, 0.6, 0.8]]);
    let gradients = Line::<3>::tangent_gradients(&current());
    (0..3).try_for_each(|component| {
        let turn = (0..3)
            .map(|direction| gradients[0][1][direction][component] * along[1][direction])
            .sum::<Quantity<Dimensionless>>();
        Assert::within(1e-12).eq_within_tols(turn, &Quantity::<Dimensionless>::from(0.0))
    })
}

#[test]
fn the_tangent_rate_of_a_rigid_rotation_is_the_angular_velocity_crossed_with_the_tangent()
-> Result<(), AssertionError> {
    let velocities = TensorRank1List::<3, Current, 2, Velocity>::from([
        [-0.3 * 1.0, 0.3 * 1.0, 0.0],
        [-0.3 * 4.0, 0.3 * 1.0, 0.0],
    ]);
    Assert::within(1e-12).eq_within_tols(
        Line::<3>::tangent_rates(&current(), &velocities),
        &TensorRank1List::<3, Current, 1, Rate>::from([[-0.18, 0.0, 0.0]]),
    )
}

#[test]
fn the_tangent_rate_is_zero_when_the_line_slides_along_itself() -> Result<(), AssertionError> {
    let velocities = TensorRank1List::<3, Current, 2, Velocity>::from([
        [0.0, 0.6 * 0.7, 0.8 * 0.7],
        [0.0, 0.6 * 1.9, 0.8 * 1.9],
    ]);
    Assert::within(1e-12).eq_within_tols(
        Line::<3>::tangent_rates(&current(), &velocities),
        &TensorRank1List::<3, Current, 1, Rate>::from([[0.0, 0.0, 0.0]]),
    )
}
