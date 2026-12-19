use crate::{
    constitutive::{
        canonical::Canonical, fluid::hyperviscous::Newtonian, solid::hyperelastic::NeoHookean,
    },
    domain::item::solid::{
        SolidItem, elastic_hyperviscous::ElasticHyperviscousItem, hyperelastic::HyperelasticItem,
        hyperviscoelastic::HyperviscoelasticItem, viscoelastic::ViscoelasticItem,
    },
    math::Quantity,
    math::{
        Rank2, Tensor, TensorArray,
        assert::{Assert, AssertionError},
    },
    mechanics::{
        DeformationGradient, DeformationGradientRate, DeformationGradientRates,
        DeformationGradients, Force,
        test::{
            get_deformation_gradient, get_deformation_gradient_rate,
            get_rotation_current_configuration, get_rotation_rate_current_configuration,
            get_rotation_reference_configuration, get_translation_current_configuration,
            get_translation_rate_current_configuration, get_translation_reference_configuration,
        },
    },
    units::{ForcePerLength, ForcePerVelocity, Length, Stress, Velocity, Viscosity},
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

crate::domain::item::test::test_solid_deformation_gradient!();

const DODECAHEDRON_EDGE: f64 = 1.2360679774997898;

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
                Assert::default()
                    .eq_within_tols(adjoint, &element.stabilization.gram(node_b, node_c))
            })
    })
}

const STEP: f64 = 1e-6;

fn hyperviscoelastic_material() -> Canonical<NeoHookean, Newtonian> {
    Canonical::from((
        NeoHookean {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        },
        Newtonian {
            bulk_viscosity: Viscosity::pascal_seconds(11.0),
            shear_viscosity: Viscosity::pascal_seconds(1.0),
        },
    ))
}

fn tolerance(value: f64) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

fn damping_scale() -> Quantity<ForcePerVelocity> {
    Quantity::new(1.7)
}

fn velocities_hourglassed() -> NodalVelocities {
    let mut velocities = velocities();
    velocities[3][0] += &Quantity::new(0.1);
    velocities[7][1] -= &Quantity::new(0.2);
    velocities[12][2] += &Quantity::new(0.15);
    velocities
}

fn moved(by: f64, node: usize, axis: usize) -> NodalCoordinates {
    let mut coordinates = coordinates_hourglassed();
    coordinates[node][axis] += Quantity::<Length>::new(by);
    coordinates
}

fn sped(by: f64, node: usize, axis: usize) -> NodalVelocities {
    let mut velocities = velocities_hourglassed();
    velocities[node][axis] += Quantity::<Velocity>::new(by);
    velocities
}

#[test]
fn stabilization_dissipation_is_zero_for_affine_velocities() -> Result<(), AssertionError> {
    Assert::default().eq_within_tols(
        element()
            .stabilization_dissipation(damping_scale(), &velocities())
            .value(),
        0.0,
    )
}

#[test]
fn stabilization_viscous_forces_are_zero_for_affine_velocities() -> Result<(), AssertionError> {
    element()
        .stabilization_viscous_forces(damping_scale(), &velocities())
        .iter()
        .try_for_each(|force| {
            force
                .iter()
                .try_for_each(|component| Assert::default().eq_within_tols(component.value(), 0.0))
        })
}

#[test]
fn stabilization_dissipation_is_positive_for_hourglass_velocities() {
    assert!(
        element()
            .stabilization_dissipation(damping_scale(), &velocities_hourglassed())
            .value()
            > 0.0
    )
}

#[test]
fn stabilization_viscous_forces_sum_to_zero() -> Result<(), AssertionError> {
    let sum = element()
        .stabilization_viscous_forces(damping_scale(), &velocities_hourglassed())
        .iter()
        .cloned()
        .sum::<Force>();
    sum.iter()
        .try_for_each(|component| tolerance(1e-12).eq_within_tols(component.value(), &0.0))
}

#[test]
fn stabilization_viscous_forces_are_the_derivative_of_the_dissipation() -> Result<(), AssertionError>
{
    let element = element();
    let forces = element.stabilization_viscous_forces(damping_scale(), &velocities_hourglassed());
    (0..element_nodes().len()).try_for_each(|node| {
        (0..3).try_for_each(|axis| {
            let dissipation = |by: f64| {
                element
                    .stabilization_dissipation(damping_scale(), &sped(by, node, axis))
                    .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[node][axis].value(),
                &((dissipation(STEP) - dissipation(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn stabilization_dampings_are_the_derivative_of_the_viscous_forces() -> Result<(), AssertionError> {
    let element = element();
    let dampings = element.stabilization_dampings(damping_scale());
    (0..element_nodes().len()).try_for_each(|node_c| {
        (0..3).try_for_each(|axis_j| {
            let forces = |by: f64| {
                element.stabilization_viscous_forces(damping_scale(), &sped(by, node_c, axis_j))
            };
            let (above, below) = (forces(STEP), forces(-STEP));
            (0..element_nodes().len()).try_for_each(|node_b| {
                (0..3).try_for_each(|axis_i| {
                    tolerance(1e-6).eq_within_tols(
                        dampings[node_b][node_c][axis_i][axis_j].value(),
                        &((above[node_b][axis_i].value() - below[node_b][axis_i].value())
                            / (2.0 * STEP)),
                    )
                })
            })
        })
    })
}

#[test]
fn the_viscous_forces_are_the_derivatives_of_the_viscous_dissipation() -> Result<(), AssertionError>
{
    let element = element();
    let model = hyperviscoelastic_material();
    let elastic = element.nodal_forces(&model, &coordinates_hourglassed(), &zero_velocities())?;
    let forces = element.nodal_forces(
        &model,
        &coordinates_hourglassed(),
        &velocities_hourglassed(),
    )?;
    (0..element_nodes().len()).try_for_each(|node| {
        (0..3).try_for_each(|axis| {
            let dissipation = |by: f64| {
                element
                    .viscous_dissipation(&model, &coordinates_hourglassed(), &sped(by, node, axis))
                    .unwrap()
                    .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[node][axis].value() - elastic[node][axis].value(),
                &((dissipation(STEP) - dissipation(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn the_forces_are_the_derivatives_of_the_dissipation_potential() -> Result<(), AssertionError> {
    let element = element();
    let model = hyperviscoelastic_material();
    let forces = element.nodal_forces(
        &model,
        &coordinates_hourglassed(),
        &velocities_hourglassed(),
    )?;
    (0..element_nodes().len()).try_for_each(|node| {
        (0..3).try_for_each(|axis| {
            let potential = |by: f64| {
                element
                    .dissipation_potential(
                        &model,
                        &coordinates_hourglassed(),
                        &sped(by, node, axis),
                    )
                    .unwrap()
                    .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[node][axis].value(),
                &((potential(STEP) - potential(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn the_dampings_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
    let element = element();
    let model = hyperviscoelastic_material();
    let dampings = element.nodal_dampings(
        &model,
        &coordinates_hourglassed(),
        &velocities_hourglassed(),
    )?;
    (0..element_nodes().len()).try_for_each(|node_c| {
        (0..3).try_for_each(|axis_j| {
            let forces = |by: f64| {
                element
                    .nodal_forces(
                        &model,
                        &coordinates_hourglassed(),
                        &sped(by, node_c, axis_j),
                    )
                    .unwrap()
            };
            let (above, below) = (forces(STEP), forces(-STEP));
            (0..element_nodes().len()).try_for_each(|node_b| {
                (0..3).try_for_each(|axis_i| {
                    tolerance(1e-6).eq_within_tols(
                        dampings[node_b][node_c][axis_i][axis_j].value(),
                        &((above[node_b][axis_i].value() - below[node_b][axis_i].value())
                            / (2.0 * STEP)),
                    )
                })
            })
        })
    })
}

#[test]
fn the_elastic_forces_are_the_derivatives_of_the_energy() -> Result<(), AssertionError> {
    let element = element();
    let model = hyperviscoelastic_material();
    let forces = element.nodal_forces(&model, &coordinates_hourglassed(), &zero_velocities())?;
    (0..element_nodes().len()).try_for_each(|node| {
        (0..3).try_for_each(|axis| {
            let energy = |by: f64| {
                HyperviscoelasticItem::helmholtz_free_energy(
                    &element,
                    &model,
                    &moved(by, node, axis),
                )
                .unwrap()
                .value()
            };
            tolerance(1e-6).eq_within_tols(
                forces[node][axis].value(),
                &((energy(STEP) - energy(-STEP)) / (2.0 * STEP)),
            )
        })
    })
}

#[test]
fn the_energy_is_that_of_the_hyperelastic_model_of_the_same_material() -> Result<(), AssertionError>
{
    let element = element();
    let hyperviscoelastic = HyperviscoelasticItem::helmholtz_free_energy(
        &element,
        &hyperviscoelastic_material(),
        &coordinates(),
    )?;
    let hyperelastic = HyperelasticItem::helmholtz_free_energy(
        &element,
        &NeoHookean {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        },
        &coordinates(),
    )?;
    tolerance(1e-12).eq_within_tols(hyperviscoelastic.value(), &hyperelastic.value())
}
