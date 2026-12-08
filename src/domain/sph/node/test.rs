use crate::{
    domain::{
        nodal::node::{BondGradientVector, Node},
        sph::{
            Kernel, ParticleError,
            search::neighbors,
            test::{cloud, cloud_in, lattice},
        },
    },
    math::{
        Current, Quantity, Reference, Scalar, TensorArray, TensorRank1, TensorRank2,
        assert::{Assert, AssertionError},
    },
    mechanics::{CurrentCoordinate, DeformationGradient, ReferenceCoordinate},
    units::{Area, Length, Volume},
};

const KERNELS: [Kernel; 2] = [Kernel::WendlandC2, Kernel::CubicSpline];

fn tolerance(value: Scalar) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

fn radius(value: Scalar) -> Quantity<Length> {
    Quantity::new(value)
}

fn volumes(number: usize, value: Scalar) -> Vec<Quantity<Volume>> {
    vec![Quantity::new(value); number]
}

fn setup() -> (
    Vec<ReferenceCoordinate>,
    Vec<Quantity<Volume>>,
    Quantity<Length>,
) {
    (cloud(600), volumes(600, 8.0 / 600.0), radius(0.5))
}

fn affine(
    coordinates: &[ReferenceCoordinate],
    gradient: [[Scalar; 3]; 3],
    translation: [Scalar; 3],
) -> Vec<CurrentCoordinate> {
    let gradient = DeformationGradient::from(gradient);
    let translation = CurrentCoordinate::from(translation);
    coordinates
        .iter()
        .map(|coordinate| &gradient * coordinate + &translation)
        .collect()
}

fn deformation_gradient(node: &Node, coordinates: &[CurrentCoordinate]) -> DeformationGradient {
    node.neighbors()
        .iter()
        .zip(node.gradient_vectors())
        .map(|(&neighbor, gradient_vector)| {
            DeformationGradient::from((&coordinates[neighbor], gradient_vector))
        })
        .sum()
}

const IDENTITY: [[Scalar; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const GENERAL: [[Scalar; 3]; 3] = [[1.2, 0.3, -0.1], [0.1, 0.9, 0.2], [-0.2, 0.05, 1.1]];

#[test]
fn a_node_has_the_volume_and_neighbors_of_its_particle_and_itself_last() {
    let (coordinates, volumes, support) = setup();
    let found = neighbors(&coordinates, support);
    let nodes =
        Node::vec_from_particles(&coordinates, &volumes, support, Kernel::default()).unwrap();
    assert_eq!(nodes.len(), coordinates.len());
    nodes.iter().enumerate().for_each(|(particle, node)| {
        assert_eq!(node.volume(), volumes[particle]);
        assert_eq!(node.neighbors().last(), Some(&particle));
        assert_eq!(
            &node.neighbors()[..node.neighbors().len() - 1],
            found[particle]
        );
        assert_eq!(node.gradient_vectors().len(), node.neighbors().len())
    })
}

#[test]
fn the_gradient_vectors_of_a_node_sum_to_zero() -> Result<(), AssertionError> {
    let (coordinates, volumes, support) = setup();
    KERNELS.iter().try_for_each(|&kernel| {
        Node::vec_from_particles(&coordinates, &volumes, support, kernel)
            .unwrap()
            .iter()
            .try_for_each(|node| {
                tolerance(1e-9).eq_within_tols(
                    node.gradient_vectors().iter().sum::<BondGradientVector>(),
                    &BondGradientVector::zero(),
                )
            })
    })
}

#[test]
fn the_reference_configuration_has_the_identity_for_a_gradient() -> Result<(), AssertionError> {
    let (coordinates, volumes, support) = setup();
    let current = affine(&coordinates, IDENTITY, [0.0; 3]);
    KERNELS.iter().try_for_each(|&kernel| {
        Node::vec_from_particles(&coordinates, &volumes, support, kernel)
            .unwrap()
            .iter()
            .try_for_each(|node| {
                tolerance(1e-8).eq_within_tols(
                    deformation_gradient(node, &current),
                    &DeformationGradient::identity(),
                )
            })
    })
}

#[test]
fn a_linear_map_has_its_gradient_at_every_particle() -> Result<(), AssertionError> {
    let (coordinates, volumes, support) = setup();
    let current = affine(&coordinates, GENERAL, [0.3, -0.2, 0.5]);
    let expected = DeformationGradient::from(GENERAL);
    KERNELS.iter().try_for_each(|&kernel| {
        Node::vec_from_particles(&coordinates, &volumes, support, kernel)
            .unwrap()
            .iter()
            .try_for_each(|node| {
                tolerance(1e-8).eq_within_tols(deformation_gradient(node, &current), &expected)
            })
    })
}

#[test]
fn a_translation_has_no_gradient() -> Result<(), AssertionError> {
    let (coordinates, volumes, support) = setup();
    let current = affine(&coordinates, [[0.0; 3]; 3], [0.3, -0.2, 0.5]);
    Node::vec_from_particles(&coordinates, &volumes, support, Kernel::default())
        .unwrap()
        .iter()
        .try_for_each(|node| {
            tolerance(1e-9).eq_within_tols(
                deformation_gradient(node, &current),
                &DeformationGradient::zero(),
            )
        })
}

#[test]
fn the_gradient_vectors_go_as_the_inverse_of_the_length() -> Result<(), AssertionError> {
    let (coordinates, volumes, support) = setup();
    let factor = 3.0;
    let scaled_coordinates: Vec<ReferenceCoordinate> = coordinates
        .iter()
        .map(|coordinate| coordinate * factor)
        .collect();
    let scaled_volumes: Vec<Quantity<Volume>> = volumes
        .iter()
        .map(|volume| *volume * factor.powi(3))
        .collect();
    let nodes =
        Node::vec_from_particles(&coordinates, &volumes, support, Kernel::default()).unwrap();
    let scaled = Node::vec_from_particles(
        &scaled_coordinates,
        &scaled_volumes,
        support * factor,
        Kernel::default(),
    )
    .unwrap();
    nodes
        .iter()
        .zip(scaled.iter())
        .try_for_each(|(node, scaled_node)| {
            assert_eq!(node.neighbors(), scaled_node.neighbors());
            node.gradient_vectors()
                .iter()
                .zip(scaled_node.gradient_vectors())
                .try_for_each(|(gradient_vector, scaled_gradient_vector)| {
                    tolerance(1e-9)
                        .eq_within_tols(&(gradient_vector / factor), scaled_gradient_vector)
                })
        })
}

#[test]
fn in_the_interior_of_a_lattice_a_bond_goes_along_its_axis_and_is_antisymmetric()
-> Result<(), AssertionError> {
    let (side, spacing) = (7, 0.1);
    let coordinates = lattice(side, spacing);
    let volumes = volumes(coordinates.len(), spacing.powi(3));
    let index = |i: usize, j: usize, k: usize| i + side * (j + side * k);
    let (a, b) = (index(3, 3, 3), index(4, 3, 3));
    KERNELS.iter().try_for_each(|&kernel| {
        let nodes = Node::vec_from_particles(&coordinates, &volumes, radius(0.25), kernel).unwrap();
        let bond = |from: usize, to: usize| -> BondGradientVector {
            let node = &nodes[from];
            let position = node.neighbors().iter().position(|&n| n == to).unwrap();
            node.gradient_vectors()[position].clone()
        };
        let (ab, ba) = (bond(a, b), bond(b, a));
        Assert::non_negative(&ab[0])?;
        tolerance(1e-9).zero_within_tols(&ab[1])?;
        tolerance(1e-9).zero_within_tols(&ab[2])?;
        tolerance(1e-9).eq_within_tols(&ab, &-ba)
    })
}

#[test]
fn a_particle_at_the_same_place_as_another_is_bonded_with_no_gradient() -> Result<(), AssertionError>
{
    let (mut coordinates, mut volumes, support) = setup();
    coordinates.push(coordinates[0].clone());
    volumes.push(volumes[0]);
    let last = coordinates.len() - 1;
    let current = affine(&coordinates, GENERAL, [0.3, -0.2, 0.5]);
    let nodes =
        Node::vec_from_particles(&coordinates, &volumes, support, Kernel::default()).unwrap();
    let position = nodes[0]
        .neighbors()
        .iter()
        .position(|&n| n == last)
        .unwrap();
    tolerance(1e-14).eq_within_tols(
        &nodes[0].gradient_vectors()[position],
        &BondGradientVector::zero(),
    )?;
    let expected = DeformationGradient::from(GENERAL);
    nodes.iter().try_for_each(|node| {
        tolerance(1e-8).eq_within_tols(deformation_gradient(node, &current), &expected)
    })
}

#[test]
fn there_is_an_error_when_the_volumes_are_not_those_of_the_coordinates() {
    let (coordinates, volumes, support) = setup();
    assert_eq!(
        Node::vec_from_particles(&coordinates, &volumes[1..], support, Kernel::default()).err(),
        Some(ParticleError::Lengths {
            coordinates: 600,
            volumes: 599
        })
    )
}

#[test]
fn there_is_an_error_when_the_support_radius_is_not_positive() {
    let (coordinates, volumes, _) = setup();
    [0.0, -0.5, Scalar::NAN].iter().for_each(|&value| {
        assert_eq!(
            Node::vec_from_particles(&coordinates, &volumes, radius(value), Kernel::default())
                .err(),
            Some(ParticleError::Radius)
        )
    })
}

#[test]
fn there_is_an_error_when_a_volume_is_not_positive() {
    let (coordinates, volumes, support) = setup();
    [0.0, -1.0, Scalar::NAN].iter().for_each(|&value| {
        let mut bad = volumes.clone();
        bad[17] = Quantity::new(value);
        assert_eq!(
            Node::vec_from_particles(&coordinates, &bad, support, Kernel::default()).err(),
            Some(ParticleError::Volume(17))
        )
    })
}

#[test]
fn there_is_an_error_when_the_neighbors_of_a_particle_do_not_span_space() {
    let singular = |coordinates: Vec<ReferenceCoordinate>| {
        let volumes = volumes(coordinates.len(), 1e-3);
        Node::vec_from_particles(&coordinates, &volumes, radius(0.25), Kernel::default()).err()
    };
    let sheet: Vec<ReferenceCoordinate> = lattice(7, 0.1).into_iter().take(49).collect();
    assert_eq!(singular(sheet), Some(ParticleError::Singular(0)));
    let line: Vec<ReferenceCoordinate> = lattice(7, 0.1).into_iter().take(7).collect();
    assert_eq!(singular(line), Some(ParticleError::Singular(0)));
    let pair = vec![
        ReferenceCoordinate::from([0.0, 0.0, 0.0]),
        ReferenceCoordinate::from([0.1, 0.0, 0.0]),
    ];
    assert_eq!(singular(pair), Some(ParticleError::Singular(0)));
    let alone = vec![ReferenceCoordinate::from([0.0, 0.0, 0.0])];
    assert_eq!(singular(alone), Some(ParticleError::Singular(0)));
    let mut far = lattice(7, 0.1);
    far.push(ReferenceCoordinate::from([10.0, 10.0, 10.0]));
    assert_eq!(singular(far), Some(ParticleError::Singular(343)))
}

#[test]
fn the_errors_say_what_they_are_about() {
    assert!(
        ParticleError::Lengths {
            coordinates: 600,
            volumes: 599
        }
        .to_string()
        .contains("600")
    );
    assert!(ParticleError::Radius.to_string().contains("radius"));
    assert!(ParticleError::Volume(17).to_string().contains("17"));
    assert!(ParticleError::Singular(23).to_string().contains("23"))
}

fn by_definition(
    coordinates: &[ReferenceCoordinate],
    volumes: &[Quantity<Volume>],
    support: Scalar,
    kernel: Kernel,
    particle: usize,
    others: &[usize],
) -> Vec<[Scalar; 3]> {
    let offset = |other: usize| -> [Scalar; 3] {
        [0, 1, 2].map(|axis| coordinates[other][axis].value() - coordinates[particle][axis].value())
    };
    let gradient = |other: usize| -> [Scalar; 3] {
        let r = offset(other);
        let distance = r.iter().map(|x| x * x).sum::<Scalar>().sqrt();
        let factor = kernel.derivative(distance / support) / support.powi(4) / distance;
        r.map(|x| factor * x)
    };
    let mut moment = [[0.0; 3]; 3];
    others.iter().for_each(|&other| {
        let (r, w) = (offset(other), gradient(other));
        (0..3)
            .for_each(|a| (0..3).for_each(|b| moment[a][b] += volumes[other].value() * w[a] * r[b]))
    });
    let cofactor = |a: usize, b: usize| -> Scalar {
        let (r0, r1) = ((a + 1) % 3, (a + 2) % 3);
        let (c0, c1) = ((b + 1) % 3, (b + 2) % 3);
        moment[r0][c0] * moment[r1][c1] - moment[r0][c1] * moment[r1][c0]
    };
    let determinant: Scalar = (0..3).map(|b| moment[0][b] * cofactor(0, b)).sum();
    let inverse = |a: usize, b: usize| cofactor(b, a) / determinant;
    others
        .iter()
        .map(|&other| {
            let w = gradient(other);
            [0, 1, 2].map(|a| {
                volumes[other].value() * (0..3).map(|b| inverse(a, b) * w[b]).sum::<Scalar>()
            })
        })
        .collect()
}

#[test]
fn the_gradient_vectors_are_those_of_their_definition() -> Result<(), AssertionError> {
    let (coordinates, _, support) = setup();
    let volumes: Vec<Quantity<Volume>> = (0..coordinates.len())
        .map(|particle| Quantity::new(8.0 / 600.0 * (1.0 + 0.5 * (particle as Scalar).sin())))
        .collect();
    let found = neighbors(&coordinates, support);
    KERNELS.iter().try_for_each(|&kernel| {
        let nodes = Node::vec_from_particles(&coordinates, &volumes, support, kernel).unwrap();
        (0..coordinates.len()).step_by(7).try_for_each(|particle| {
            let expected = by_definition(
                &coordinates,
                &volumes,
                support.value(),
                kernel,
                particle,
                &found[particle],
            );
            expected.iter().enumerate().try_for_each(|(bond, vector)| {
                (0..3).try_for_each(|axis| {
                    tolerance(1e-8).eq_within_tols(
                        nodes[particle].gradient_vectors()[bond][axis].value(),
                        &vector[axis],
                    )
                })
            })
        })
    })
}

fn areas(
    number: usize,
    value: Scalar,
    thickness: Scalar,
) -> (Vec<Quantity<Area>>, Quantity<Length>) {
    (vec![Quantity::new(value); number], Quantity::new(thickness))
}

fn the_gradient_vectors_in_two_dimensions() -> (Vec<Node<2>>, Vec<ReferenceCoordinate<2>>) {
    let coordinates = cloud_in::<2>(400);
    let nodes = Node::vec_from_particles(
        &coordinates,
        &areas(400, 4.0 / 400.0, 1.0),
        radius(0.4),
        Kernel::default(),
    )
    .unwrap();
    (nodes, coordinates)
}

#[test]
fn the_gradient_vectors_of_a_node_sum_to_zero_in_two_dimensions() -> Result<(), AssertionError> {
    the_gradient_vectors_in_two_dimensions()
        .0
        .iter()
        .try_for_each(|node| {
            tolerance(1e-9).eq_within_tols(
                node.gradient_vectors()
                    .iter()
                    .sum::<BondGradientVector<2>>(),
                &BondGradientVector::zero(),
            )
        })
}

#[test]
fn an_affine_motion_has_its_matrix_for_a_gradient_in_two_dimensions() -> Result<(), AssertionError>
{
    let (nodes, coordinates) = the_gradient_vectors_in_two_dimensions();
    let matrix = TensorRank2::<2, Current, Reference>::from([[1.2, 0.3], [-0.1, 0.9]]);
    let translation = TensorRank1::<2, Current, Length>::from([0.4, -0.2]);
    let current: Vec<TensorRank1<2, Current, Length>> = coordinates
        .iter()
        .map(|coordinate| &matrix * coordinate + &translation)
        .collect();
    nodes.iter().try_for_each(|node| {
        let gradient = node
            .neighbors()
            .iter()
            .zip(node.gradient_vectors())
            .map(|(&neighbor, gradient_vector)| {
                TensorRank2::<2, Current, Reference>::from((&current[neighbor], gradient_vector))
            })
            .sum::<TensorRank2<2, Current, Reference>>();
        tolerance(1e-9).eq_within_tols(gradient, &matrix)
    })
}

#[test]
fn a_node_in_two_dimensions_is_singular_when_its_neighbors_are_on_a_line() {
    let coordinates: Vec<ReferenceCoordinate<2>> =
        (0..5).map(|i| [0.1 * i as Scalar, 0.0].into()).collect();
    let error = Node::vec_from_particles(
        &coordinates,
        &areas(5, 0.01, 1.0),
        radius(0.25),
        Kernel::default(),
    );
    assert!(matches!(error, Err(ParticleError::Singular(_))))
}

#[test]
fn a_node_in_two_dimensions_stands_for_its_area_times_the_thickness() -> Result<(), AssertionError>
{
    let coordinates = cloud_in::<2>(400);
    let nodes = Node::vec_from_particles(
        &coordinates,
        &areas(400, 4.0 / 400.0, 0.25),
        radius(0.4),
        Kernel::default(),
    )
    .unwrap();
    nodes.iter().try_for_each(|node| {
        tolerance(1e-12).eq_within_tols(node.volume(), &Quantity::<Volume>::new(4.0 / 400.0 * 0.25))
    })
}

#[test]
fn the_gradient_vectors_in_two_dimensions_do_not_depend_on_the_thickness()
-> Result<(), AssertionError> {
    let coordinates = cloud_in::<2>(400);
    let nodes = |thickness: Scalar| {
        Node::vec_from_particles(
            &coordinates,
            &areas(400, 4.0 / 400.0, thickness),
            radius(0.4),
            Kernel::default(),
        )
        .unwrap()
    };
    let (thin, thick) = (nodes(1e-9), nodes(100.0));
    thin.iter().zip(&thick).try_for_each(|(thin, thick)| {
        thin.gradient_vectors()
            .iter()
            .zip(thick.gradient_vectors())
            .try_for_each(|(a, b)| tolerance(1e-9).eq_within_tols(a, b))
    })
}

#[test]
fn a_thickness_that_is_not_a_positive_number_is_an_error() {
    let coordinates = cloud_in::<2>(400);
    [0.0, -1.0, Scalar::NAN].iter().for_each(|&thickness| {
        assert_eq!(
            Node::vec_from_particles(
                &coordinates,
                &areas(400, 4.0 / 400.0, thickness),
                radius(0.4),
                Kernel::default(),
            )
            .err(),
            Some(ParticleError::Thickness)
        )
    })
}

#[test]
fn a_node_in_one_dimension_stands_for_its_length_times_the_cross_section()
-> Result<(), AssertionError> {
    let coordinates: Vec<ReferenceCoordinate<1>> =
        (0..10).map(|i| [0.1 * i as Scalar].into()).collect();
    let nodes = Node::vec_from_particles(
        &coordinates,
        &(
            vec![Quantity::<Length>::new(0.1); 10],
            Quantity::<Area>::new(0.02),
        ),
        radius(0.25),
        Kernel::default(),
    )
    .unwrap();
    nodes.iter().try_for_each(|node| {
        tolerance(1e-12).eq_within_tols(node.volume(), &Quantity::<Volume>::new(0.002))
    })
}

mod plane_strain {
    use super::*;
    use crate::{
        constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
        domain::{
            NodalCoordinates,
            item::solid::{elastic::ElasticItem, hyperelastic::HyperelasticItem},
        },
        math::TensorRank1,
        units::Stress,
    };

    const STEP: Scalar = 1e-6;

    fn material() -> PlaneStrain<NeoHookean> {
        PlaneStrain(NeoHookean {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        })
    }

    fn deformed() -> (Vec<Node<2>>, NodalCoordinates<2>) {
        let (nodes, reference) = the_gradient_vectors_in_two_dimensions();
        let current = reference
            .iter()
            .map(|x| {
                let (a, b) = (x[0].value(), x[1].value());
                TensorRank1::<2, Current, Length>::from([
                    1.1 * a + 0.2 * b + 0.03 * (3.0 * b).sin(),
                    -0.1 * a + 0.9 * b + 0.03 * (2.0 * a).cos(),
                ])
            })
            .collect();
        (nodes, current)
    }

    fn moved(
        coordinates: &NodalCoordinates<2>,
        node: usize,
        axis: usize,
        by: Scalar,
    ) -> NodalCoordinates<2> {
        let mut coordinates = coordinates.clone();
        coordinates[node][axis] += Quantity::new(by);
        coordinates
    }

    #[test]
    fn the_forces_of_a_node_sum_to_zero() -> Result<(), AssertionError> {
        let (nodes, coordinates) = deformed();
        nodes.iter().try_for_each(|node| {
            let forces = node.nodal_forces(&material(), &coordinates).unwrap();
            (0..2).try_for_each(|i| {
                tolerance(1e-9).eq_within_tols(
                    forces.iter().map(|force| force[i].value()).sum::<Scalar>(),
                    &0.0,
                )
            })
        })
    }

    #[test]
    fn the_forces_are_the_derivatives_of_the_energy() -> Result<(), AssertionError> {
        let (nodes, coordinates) = deformed();
        nodes.iter().step_by(37).try_for_each(|node| {
            let forces = node.nodal_forces(&material(), &coordinates).unwrap();
            node.neighbors()
                .iter()
                .enumerate()
                .try_for_each(|(bond, &neighbor)| {
                    (0..2).try_for_each(|axis| {
                        let energy = |by: Scalar| {
                            node.helmholtz_free_energy(
                                &material(),
                                &moved(&coordinates, neighbor, axis, by),
                            )
                            .unwrap()
                            .value()
                        };
                        tolerance(1e-5).eq_within_tols(
                            forces[bond][axis].value(),
                            &((energy(STEP) - energy(-STEP)) / (2.0 * STEP)),
                        )
                    })
                })
        })
    }

    #[test]
    fn the_stiffnesses_are_the_derivatives_of_the_forces() -> Result<(), AssertionError> {
        let (nodes, coordinates) = deformed();
        nodes.iter().step_by(53).try_for_each(|node| {
            let stiffnesses = node.nodal_stiffnesses(&material(), &coordinates).unwrap();
            node.neighbors()
                .iter()
                .enumerate()
                .try_for_each(|(bond_b, &neighbor)| {
                    (0..2).try_for_each(|axis| {
                        let forces = |by: Scalar| {
                            node.nodal_forces(&material(), &moved(&coordinates, neighbor, axis, by))
                                .unwrap()
                        };
                        let (plus, minus) = (forces(STEP), forces(-STEP));
                        (0..node.neighbors().len()).try_for_each(|bond_a| {
                            (0..2).try_for_each(|i| {
                                tolerance(1e-5).eq_within_tols(
                                    stiffnesses[bond_a][bond_b][i][axis].value(),
                                    &((plus[bond_a][i].value() - minus[bond_a][i].value())
                                        / (2.0 * STEP)),
                                )
                            })
                        })
                    })
                })
        })
    }

    #[test]
    fn an_unstretched_plane_has_no_force() -> Result<(), AssertionError> {
        let (nodes, reference) = the_gradient_vectors_in_two_dimensions();
        let current: NodalCoordinates<2> = reference
            .iter()
            .map(|x| TensorRank1::<2, Current, Length>::from([x[0].value(), x[1].value()]))
            .collect();
        nodes.iter().try_for_each(|node| {
            node.nodal_forces(&material(), &current)
                .unwrap()
                .iter()
                .try_for_each(|force| {
                    (0..2).try_for_each(|i| tolerance(1e-9).eq_within_tols(force[i].value(), &0.0))
                })
        })
    }
}
