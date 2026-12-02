use crate::{
    domain::block::element::solid::SolidElement,
    math::Quantity,
    math::{
        Rank2, Tensor, TensorArray,
        assert::{Assert, AssertionError},
    },
    mechanics::{
        DeformationGradient, DeformationGradientRate, DeformationGradientRates,
        DeformationGradients,
        test::{
            get_deformation_gradient, get_deformation_gradient_rate,
            get_rotation_current_configuration, get_rotation_rate_current_configuration,
            get_rotation_reference_configuration, get_translation_current_configuration,
            get_translation_rate_current_configuration, get_translation_reference_configuration,
        },
    },
    units::ForcePerLength,
    vem::{
        NodalCoordinates, NodalReferenceCoordinates, NodalVelocities,
        element::{
            DEFAULT_STABILIZATION, Element, ElementNodalReferenceCoordinates, VirtualElement,
        },
    },
};

type DeformationGradientList = DeformationGradients;
type DeformationGradientRateList = DeformationGradientRates;

fn element_faces() -> Vec<usize> {
    (0..12).collect()
}

fn element_nodes() -> Vec<usize> {
    (0..20).collect()
}

fn faces_nodes() -> Vec<Vec<usize>> {
    vec![
        vec![16, 17, 4, 8, 0],
        vec![12, 13, 2, 16, 0],
        vec![8, 9, 1, 12, 0],
        vec![9, 5, 19, 18, 1],
        vec![18, 3, 13, 12, 1],
        vec![10, 6, 17, 16, 2],
        vec![13, 3, 11, 10, 2],
        vec![7, 11, 3, 18, 19],
        vec![14, 5, 9, 8, 4],
        vec![6, 15, 14, 4, 17],
        vec![5, 14, 15, 7, 19],
        vec![6, 10, 11, 7, 15],
    ]
}

fn reference_coordinates() -> NodalReferenceCoordinates {
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    NodalReferenceCoordinates::from(vec![
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [0.0, -phi, -1.0 / phi],
        [0.0, -phi, 1.0 / phi],
        [0.0, phi, -1.0 / phi],
        [0.0, phi, 1.0 / phi],
        [-phi, -1.0 / phi, 0.0],
        [-phi, 1.0 / phi, 0.0],
        [phi, -1.0 / phi, 0.0],
        [phi, 1.0 / phi, 0.0],
        [-1.0 / phi, 0.0, -phi],
        [1.0 / phi, 0.0, -phi],
        [-1.0 / phi, 0.0, phi],
        [1.0 / phi, 0.0, phi],
    ])
}

fn reference_coordinates_transformed() -> NodalReferenceCoordinates {
    reference_coordinates()
        .iter()
        .map(|reference_coordinate| {
            get_rotation_reference_configuration() * reference_coordinate
                + get_translation_reference_configuration()
        })
        .collect()
}

fn coordinates() -> NodalCoordinates {
    reference_coordinates()
        .iter()
        .map(|reference_coordinate| get_deformation_gradient() * reference_coordinate)
        .collect()
}

fn coordinates_transformed() -> NodalCoordinates {
    coordinates()
        .iter()
        .map(|coordinate| {
            get_rotation_current_configuration() * coordinate
                + get_translation_current_configuration()
        })
        .collect()
}

fn velocities() -> NodalVelocities {
    reference_coordinates()
        .iter()
        .map(|reference_coordinate| get_deformation_gradient_rate() * reference_coordinate)
        .collect()
}

fn velocities_transformed() -> NodalVelocities {
    coordinates()
        .iter()
        .zip(velocities().iter())
        .map(|(coordinate, velocity)| {
            get_rotation_current_configuration() * velocity
                + get_rotation_rate_current_configuration() * coordinate
                + get_translation_rate_current_configuration()
        })
        .collect()
}

fn element_nodal_reference_coordinates(
    reference: &NodalReferenceCoordinates,
) -> ElementNodalReferenceCoordinates {
    element_faces()
        .iter()
        .map(|&face| {
            faces_nodes()[face]
                .iter()
                .map(|&node| reference[node].clone())
                .collect()
        })
        .collect()
}

fn element() -> Element {
    Element::from((
        element_nodal_reference_coordinates(&reference_coordinates()),
        element_faces().as_slice(),
        element_nodes().as_slice(),
        faces_nodes().as_slice(),
        DEFAULT_STABILIZATION,
    ))
}

fn element_transformed() -> Element {
    Element::from((
        element_nodal_reference_coordinates(&reference_coordinates_transformed()),
        element_faces().as_slice(),
        element_nodes().as_slice(),
        faces_nodes().as_slice(),
        DEFAULT_STABILIZATION,
    ))
}

fn number_of_gradients() -> usize {
    element().gradient_vectors().len()
}

fn identity_deformation_gradients() -> DeformationGradientList {
    (0..number_of_gradients())
        .map(|_| DeformationGradient::identity())
        .collect()
}

fn zero_deformation_gradient_rates() -> DeformationGradientRateList {
    (0..number_of_gradients())
        .map(|_| DeformationGradientRate::zero())
        .collect()
}

fn zero_velocities() -> NodalVelocities {
    NodalVelocities::zero(reference_coordinates().len())
}

crate::domain::block::element::test::test_solid_deformation_gradient!();

const DODECAHEDRON_EDGE: f64 = 0.7639320225002103;

fn l_prism_coordinates() -> NodalReferenceCoordinates {
    let polygon = [
        [0.0, 0.0],
        [3.0, 0.0],
        [3.0, 1.0],
        [1.0, 1.0],
        [1.0, 3.0],
        [0.0, 3.0],
    ];
    [0.0, 1.0]
        .iter()
        .flat_map(|&z| polygon.iter().map(move |&[x, y]| [x, y, z]))
        .collect::<Vec<_>>()
        .into()
}

fn l_prism_faces_nodes() -> Vec<Vec<usize>> {
    let mut faces = vec![vec![0, 5, 4, 3, 2, 1], vec![6, 7, 8, 9, 10, 11]];
    (0..6).for_each(|i| faces.push(vec![i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6]));
    faces
}

fn l_prism() -> Element {
    let faces_nodes = l_prism_faces_nodes();
    let coordinates = l_prism_coordinates();
    let faces = (0..faces_nodes.len()).collect::<Vec<_>>();
    let nodes = (0..coordinates.len()).collect::<Vec<_>>();
    (
        faces_nodes
            .iter()
            .map(|face_nodes| {
                face_nodes
                    .iter()
                    .map(|&node| coordinates[node].clone())
                    .collect()
            })
            .collect::<ElementNodalReferenceCoordinates>(),
        faces.as_slice(),
        nodes.as_slice(),
        faces_nodes.as_slice(),
        DEFAULT_STABILIZATION,
    )
        .into()
}

fn gradients_reproduce_linear_fields(
    element: &Element,
    coordinates: &NodalReferenceCoordinates,
) -> Result<(), AssertionError> {
    (0..3).try_for_each(|i| {
        (0..3).try_for_each(|j| {
            Assert::default().eq_within_tols(
                coordinates
                    .iter()
                    .zip(element.gradient_vectors()[0].iter())
                    .map(|(coordinate, gradient)| (coordinate[i] * gradient[j]).value())
                    .sum::<f64>(),
                if i == j { 1.0 } else { 0.0 },
            )
        })
    })
}

#[test]
fn volume_is_that_of_a_dodecahedron() -> Result<(), AssertionError> {
    let edge = DODECAHEDRON_EDGE;
    Assert::default().eq_within_tols(
        element().volume().value(),
        (15.0 + 7.0 * 5.0_f64.sqrt()) / 4.0 * edge.powi(3),
    )
}

#[test]
fn gradients_reproduce_linear_fields_on_a_dodecahedron() -> Result<(), AssertionError> {
    gradients_reproduce_linear_fields(&element(), &reference_coordinates())
}

#[test]
fn volume_is_exact_when_the_vertex_average_is_outside() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(l_prism().volume().value(), 5.0)
}

#[test]
fn gradients_reproduce_linear_fields_when_the_vertex_average_is_outside()
-> Result<(), AssertionError> {
    gradients_reproduce_linear_fields(&l_prism(), &l_prism_coordinates())
}

fn scale() -> Quantity<ForcePerLength> {
    Quantity::new(2.5)
}

fn coordinates_hourglassed() -> NodalCoordinates {
    let mut coordinates = coordinates();
    coordinates[3][0] += &Quantity::new(0.1);
    coordinates[7][1] -= &Quantity::new(0.2);
    coordinates[12][2] += &Quantity::new(0.15);
    coordinates
}

#[test]
fn stabilization_energy_is_zero_for_affine_coordinates() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        element()
            .stabilization_energy(scale(), &coordinates())
            .value(),
        0.0,
    )
}

#[test]
fn stabilization_forces_are_zero_for_affine_coordinates() -> Result<(), AssertionError> {
    element()
        .stabilization_forces(scale(), &coordinates())
        .iter()
        .try_for_each(|force| Assert::default().zero_within_tols(force))
}

#[test]
fn stabilization_energy_is_positive_for_hourglass_modes() {
    assert!(
        element()
            .stabilization_energy(scale(), &coordinates_hourglassed())
            .value()
            > 0.0
    )
}

#[test]
fn stabilization_energy_is_objective() -> Result<(), AssertionError> {
    let rotated = coordinates_hourglassed()
        .iter()
        .map(|coordinate| {
            get_rotation_current_configuration() * coordinate
                + get_translation_current_configuration()
        })
        .collect();
    Assert::default().eq_within_tols(
        element().stabilization_energy(scale(), &rotated),
        &element().stabilization_energy(scale(), &coordinates_hourglassed()),
    )
}

#[test]
fn stabilization_forces_sum_to_zero() -> Result<(), AssertionError> {
    let forces = element().stabilization_forces(scale(), &coordinates_hourglassed());
    (0..3).try_for_each(|i| {
        Assert::default().eq_within_tols(
            forces.iter().map(|force| force[i].value()).sum::<f64>(),
            0.0,
        )
    })
}

#[test]
fn stabilization_forces_are_the_stiffness_times_the_coordinates() -> Result<(), AssertionError> {
    let element = element();
    let coordinates = coordinates_hourglassed();
    let stiffnesses = element.stabilization_stiffnesses(scale());
    element
        .stabilization_forces(scale(), &coordinates)
        .iter()
        .zip(stiffnesses.iter())
        .try_for_each(|(force, stiffnesses_row)| {
            (0..3).try_for_each(|i| {
                Assert::default().eq_within_tols(
                    force[i],
                    &stiffnesses_row
                        .iter()
                        .zip(coordinates.iter())
                        .map(|(stiffness, coordinate)| {
                            (0..3)
                                .map(|j| stiffness[i][j] * coordinate[j])
                                .sum::<Quantity<_>>()
                        })
                        .sum(),
                )
            })
        })
}

#[test]
fn stabilization_forces_are_the_energy_gradient() -> Result<(), AssertionError> {
    let element = element();
    let coordinates = coordinates_hourglassed();
    let forces = element.stabilization_forces(scale(), &coordinates);
    let step = Quantity::new(1e-6);
    [(3, 0), (7, 1), (12, 2), (0, 0)]
        .iter()
        .try_for_each(|&(node, i)| {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[node][i] += &step;
            minus[node][i] -= &step;
            Assert::default().eq_within_fd_tol(
                forces[node][i],
                &((element.stabilization_energy(scale(), &plus)
                    - element.stabilization_energy(scale(), &minus))
                    / (2.0 * step)),
            )
        })
}

fn linear_field() -> Vec<Quantity> {
    reference_coordinates()
        .iter()
        .map(|coordinate| {
            Quantity::new(
                1.5 + 2.0 * coordinate[0].value() - 0.5 * coordinate[1].value()
                    + coordinate[2].value(),
            )
        })
        .collect()
}

fn hourglassed_field() -> Vec<Quantity> {
    linear_field()
        .into_iter()
        .enumerate()
        .map(|(node, field)| field + Quantity::new(if node % 3 == 0 { 0.3 } else { -0.1 }))
        .collect()
}

#[test]
fn offsets_are_zero_for_linear_fields() -> Result<(), AssertionError> {
    element()
        .stabilization
        .offsets(linear_field().iter())
        .iter()
        .try_for_each(|offset| Assert::default().eq_within_tols(offset.value(), 0.0))
}

#[test]
fn gram_rows_sum_to_zero() -> Result<(), AssertionError> {
    let element = element();
    let num_nodes = reference_coordinates().len();
    (0..num_nodes).try_for_each(|node_b| {
        Assert::default().eq_within_tols(
            (0..num_nodes)
                .map(|node_c| element.stabilization.gram(node_b, node_c))
                .sum::<Quantity>()
                .value(),
            0.0,
        )
    })
}

#[test]
fn adjoint_is_the_transpose_of_the_offsets() -> Result<(), AssertionError> {
    let element = element();
    let values = hourglassed_field();
    let weights = linear_field().into_iter().rev().collect::<Vec<Quantity>>();
    Assert::default().eq_within_tols(
        element
            .stabilization
            .offsets(values.iter())
            .iter()
            .zip(weights.iter())
            .map(|(offset, weight)| offset * weight)
            .sum::<Quantity>(),
        &values
            .iter()
            .zip(element.stabilization.adjoint(&weights))
            .map(|(value, adjoint)| value * adjoint)
            .sum(),
    )
}

#[test]
fn gram_is_the_adjoint_of_the_offsets() -> Result<(), AssertionError> {
    let element = element();
    let num_nodes = reference_coordinates().len();
    (0..num_nodes).try_for_each(|node_c| {
        let unit = (0..num_nodes)
            .map(|node| Quantity::new(if node == node_c { 1.0 } else { 0.0 }))
            .collect::<Vec<Quantity>>();
        element
            .stabilization
            .adjoint(&element.stabilization.offsets(unit.iter()))
            .iter()
            .enumerate()
            .try_for_each(|(node_b, adjoint)| {
                Assert::default().eq_within_tols(
                    adjoint.value(),
                    element.stabilization.gram(node_b, node_c).value(),
                )
            })
    })
}
