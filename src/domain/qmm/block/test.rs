use super::Block;
use crate::{
    constitutive::solid::{elastic::Elastic, hyperelastic::NeoHookean},
    domain::qmm::test::cube,
    domain::{
        ElementModel, Minimize, NodalCoordinates, NodalReferenceCoordinates, Root,
        boundary::{Enforcement, Loads, Rows, Solid},
        qmm::{Discretization, Support},
        solid::{
            NodalForcesSolid, NodalStiffnessesSolid, SolidElements, elastic::ElasticElements,
            hyperelastic::HyperelasticElements,
        },
    },
    geometry::mesh::Mesh,
    math::{
        EPSILON, Quantity, Tensor,
        assert::{Assert, AssertionError, perturbation},
        optimize::{NewtonRaphson, Prescription},
    },
    mechanics::{DeformationGradient, Displacement, Traction},
    units::{Length, Stress},
};
use core::array::from_fn;

fn constitutive_model() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn mesh() -> Mesh<3> {
    cube(8)
}

fn discretization_of(
    mesh: &Mesh<3>,
    approximation: f64,
    quadrature: f64,
    threads: usize,
) -> Discretization {
    let support = |spacing, reach| Support {
        spacing: Quantity::new(spacing),
        reach,
    };
    Discretization::new(
        mesh,
        support(approximation, 2.6),
        support(quadrature, 3.6),
        3,
        threads,
    )
    .unwrap()
}

fn discretization() -> Discretization {
    discretization_of(&mesh(), 0.4, 0.2, 1)
}

fn apply(
    deformation_gradient: &DeformationGradient,
    reference: &NodalReferenceCoordinates<3>,
) -> NodalCoordinates<3> {
    reference
        .iter()
        .map(|reference_coordinate| deformation_gradient * reference_coordinate)
        .collect()
}

fn deformation_gradient() -> DeformationGradient {
    [[1.1, 0.05, 0.0], [0.0, 0.9, 0.02], [-0.03, 0.0, 1.2]].into()
}

fn on_the_boundary(reference: &NodalReferenceCoordinates<3>, node: usize) -> bool {
    (0..3).any(|c| {
        let x = reference[node][c].value();
        x < 1e-12 || x > 1.0 - 1e-12
    })
}

#[test]
fn patch_test_uniform_deformation_gradient() {
    let discretization = discretization();
    let reference = discretization.coordinates().clone();
    let block = Block::from(((), discretization));
    let current = apply(&deformation_gradient(), &reference);
    let gradients = block.deformation_gradients(&current);
    assert!(!gradients.is_empty());
    gradients
        .iter()
        .try_for_each(|gradient| {
            Assert::default().eq_within_tols(gradient, &deformation_gradient())
        })
        .unwrap()
}

#[test]
fn nodal_forces_and_stiffnesses_finite_difference() -> Result<(), AssertionError> {
    let discretization = discretization();
    let reference = discretization.coordinates().clone();
    let block = Block::from((constitutive_model(), discretization));
    let mut coordinates = apply(&deformation_gradient(), &reference);
    coordinates[1] += Displacement::from([0.03, -0.02, 0.015]);
    let nodal_stiffnesses = block.nodal_stiffnesses(&coordinates).unwrap();
    let number_of_nodes = reference.len();
    let mut finite_difference = NodalStiffnessesSolid::<3>::zero(number_of_nodes);
    (0..number_of_nodes).for_each(|node_b| {
        (0..3).for_each(|j| {
            let mut perturbed = coordinates.clone();
            perturbed[node_b][j] += perturbation::<Length>(0.5 * EPSILON);
            let forces_plus = block.nodal_forces(&perturbed).unwrap();
            perturbed[node_b][j] -= perturbation::<Length>(EPSILON);
            let forces_minus = block.nodal_forces(&perturbed).unwrap();
            (0..number_of_nodes).for_each(|node_a| {
                (0..3).for_each(|i| {
                    finite_difference[node_a][node_b][i][j] = (forces_plus[node_a][i]
                        - forces_minus[node_a][i])
                        / perturbation::<Length>(EPSILON);
                })
            })
        })
    });
    Assert::default().eq_within_fd_tol(&nodal_stiffnesses, &finite_difference)
}

#[test]
fn nodal_forces_are_the_gradient_of_the_helmholtz_free_energy() -> Result<(), AssertionError> {
    let discretization = discretization();
    let reference = discretization.coordinates().clone();
    let block = Block::from((constitutive_model(), discretization));
    let mut coordinates = apply(&deformation_gradient(), &reference);
    coordinates[1] += Displacement::from([0.03, -0.02, 0.015]);
    let forces = block.nodal_forces(&coordinates).unwrap();
    (0..reference.len()).try_for_each(|node| {
        (0..3).try_for_each(|j| {
            let mut perturbed = coordinates.clone();
            perturbed[node][j] += perturbation::<Length>(0.5 * EPSILON);
            let energy_plus = block.helmholtz_free_energy(&perturbed).unwrap();
            perturbed[node][j] -= perturbation::<Length>(EPSILON);
            let energy_minus = block.helmholtz_free_energy(&perturbed).unwrap();
            let gradient = (energy_plus - energy_minus) / perturbation::<Length>(EPSILON);
            Assert::default().eq_within_fd_tol(forces[node][j], &gradient)
        })
    })
}

// The one seed off the boundary has a basis function that is nonzero on the
// constrained boundary, so the exact affine field is not an equilibrium of it
// without tractions, and the solution is only close to that field. With the
// tractions, it is exact, as the test below shows.
#[test]
fn solve_approximates_an_affine_field_from_its_boundary_values() -> Result<(), AssertionError> {
    let discretization = discretization();
    let reference = discretization.coordinates().clone();
    let number_of_nodes = reference.len();
    let boundary: Vec<usize> = (0..number_of_nodes)
        .filter(|&node| on_the_boundary(&reference, node))
        .collect();
    assert!(boundary.len() < number_of_nodes, "no interior seed");
    let held = boundary.iter().fold(
        Rows::<Solid<3>>::new(Enforcement::Elimination),
        |rows, &node| {
            let target = &deformation_gradient() * &reference[node];
            (0..3).fold(rows, |rows, c| {
                rows.hold(3 * node + c, Prescription::Absolute(target[c].value()))
            })
        },
    );
    let block = Block::from((constitutive_model(), discretization.clone()));
    let model = discretization.model(constitutive_model());
    let coordinates = Root::root(&model, &held, &(), NewtonRaphson::default())?;
    let expected = apply(&deformation_gradient(), &reference);
    boundary.iter().try_for_each(|&node| {
        Assert::default().eq_within_tols(&coordinates[node], &expected[node])
    })?;
    let largest = |errors: Vec<f64>| errors.into_iter().fold(0.0, f64::max);
    let position_error = largest(
        (0..number_of_nodes)
            .flat_map(|node| (0..3).map(move |c| (node, c)))
            .map(|(node, c)| (coordinates[node][c] - expected[node][c]).value().abs())
            .collect(),
    );
    let gradient_error = largest(
        block
            .deformation_gradients(&coordinates)
            .iter()
            .flat_map(|gradient| (0..3).flat_map(move |i| (0..3).map(move |j| (gradient, i, j))))
            .map(|(gradient, i, j)| {
                (gradient[i][j] - deformation_gradient()[i][j])
                    .value()
                    .abs()
            })
            .collect(),
    );
    assert!(position_error < 0.05, "position error {position_error}");
    assert!(gradient_error < 0.05, "gradient error {gradient_error}");
    Ok(())
}

#[test]
fn minimizing_the_energy_agrees_with_solving_for_zero_force() -> Result<(), AssertionError> {
    let discretization = discretization();
    let reference = discretization.coordinates().clone();
    let number_of_nodes = reference.len();
    let boundary: Vec<usize> = (0..number_of_nodes)
        .filter(|&node| on_the_boundary(&reference, node))
        .collect();
    assert!(boundary.len() < number_of_nodes, "no interior seed");
    let held = boundary.iter().fold(
        Rows::<Solid<3>>::new(Enforcement::Elimination),
        |rows, &node| {
            let target = &deformation_gradient() * &reference[node];
            (0..3).fold(rows, |rows, c| {
                rows.hold(3 * node + c, Prescription::Absolute(target[c].value()))
            })
        },
    );
    let model = discretization.model(constitutive_model());
    let by_root = Root::root(&model, &held, &(), NewtonRaphson::default())?;
    let by_minimize = Minimize::minimize(&model, &held, &(), NewtonRaphson::default())?;
    (0..number_of_nodes).try_for_each(|node| {
        Assert {
            abs_tol: 1e-9,
            rel_tol: 1e-9,
            ..Default::default()
        }
        .eq_within_tols(&by_root[node], &by_minimize[node])
    })
}

fn recovers_an_affine_field_exactly_with_tractions(
    mesh: Mesh<3>,
    discretization: Discretization,
) -> Result<(), AssertionError> {
    let reference = discretization.coordinates().clone();
    let number_of_nodes = reference.len();
    let boundary: Vec<usize> = (0..number_of_nodes)
        .filter(|&node| on_the_boundary(&reference, node))
        .collect();
    assert!(boundary.len() < number_of_nodes, "no interior seed");
    let held = boundary.iter().fold(
        Rows::<Solid<3>>::new(Enforcement::Multipliers),
        |rows, &node| {
            let target = &deformation_gradient() * &reference[node];
            (0..3).fold(rows, |rows, c| {
                rows.hold(3 * node + c, Prescription::Absolute(target[c].value()))
            })
        },
    );
    let stress = constitutive_model()
        .first_piola_kirchhoff_stress(&deformation_gradient())
        .unwrap();
    let mut external = NodalForcesSolid::<3>::zero(number_of_nodes);
    (0..3)
        .flat_map(|axis| [(axis, 0.0, -1.0), (axis, 1.0, 1.0)])
        .for_each(|(axis, side, sign)| {
            let faces: Vec<Vec<usize>> = mesh
                .exterior_faces()
                .into_iter()
                .filter(|face| {
                    face.iter()
                        .all(|&node| (mesh.coordinates()[node][axis].value() - side).abs() < 1e-12)
                })
                .collect();
            let traction = Traction::from(from_fn(|i| sign * stress[i][axis].value()));
            external += &discretization.traction(&mesh, &faces, &traction).unwrap();
        });
    let block = Block::from((constitutive_model(), discretization.clone()));
    let model = discretization.model(constitutive_model());
    let loads = Loads::<Solid<3>>::new()
        .nodal_forces(model.coordinates(), external)
        .unwrap();
    let coordinates = Root::root(&model, &held, &loads, NewtonRaphson::default())?;
    let expected = apply(&deformation_gradient(), &reference);
    (0..number_of_nodes).try_for_each(|node| {
        Assert::default().eq_within_tols(&coordinates[node], &expected[node])
    })?;
    block
        .deformation_gradients(&coordinates)
        .iter()
        .try_for_each(|gradient| {
            Assert::default().eq_within_tols(gradient, &deformation_gradient())
        })
}

#[test]
fn solve_recovers_an_affine_field_exactly_with_tractions() -> Result<(), AssertionError> {
    recovers_an_affine_field_exactly_with_tractions(mesh(), discretization())
}

#[test]
fn solve_recovers_an_affine_field_exactly_with_tractions_on_a_finer_seeding()
-> Result<(), AssertionError> {
    let mesh = cube(24);
    let discretization = discretization_of(&mesh, 0.15, 0.075, usize::MAX);
    assert!(discretization.coordinates().len() > 200);
    recovers_an_affine_field_exactly_with_tractions(mesh, discretization)
}

mod planar {
    use super::*;
    use crate::{
        constitutive::solid::PlaneStrain,
        domain::{
            qmm::test::square,
            solid::mass::{LumpedMassElements, NodalLumpedMasses},
        },
        math::{Current, Reference, TensorRank1, TensorRank2},
        mechanics::DeformationGradient,
        units::Density,
    };

    const THICKNESS: f64 = 0.5;

    fn supports() -> [Support; 2] {
        [(0.3, 2.6), (0.15, 3.6)].map(|(spacing, reach)| Support {
            spacing: Quantity::new(spacing),
            reach,
        })
    }

    fn discretization(mesh: &Mesh<2>) -> Discretization<2> {
        let [approximation, quadrature] = supports();
        Discretization::extruded(
            mesh,
            Quantity::new(THICKNESS),
            approximation,
            quadrature,
            3,
            1,
        )
        .unwrap()
    }

    fn deformation_gradient() -> TensorRank2<2, Current, Reference> {
        [[1.1, 0.05], [-0.03, 0.9]].into()
    }

    fn embedded() -> DeformationGradient {
        [[1.1, 0.05, 0.0], [-0.03, 0.9, 0.0], [0.0, 0.0, 1.0]].into()
    }

    #[test]
    fn a_thickness_that_is_not_positive_is_an_error() {
        let [approximation, quadrature] = supports();
        [0.0, -1.0, f64::NAN].into_iter().for_each(|thickness| {
            assert!(
                Discretization::extruded(
                    &square(8),
                    Quantity::new(thickness),
                    approximation,
                    quadrature,
                    3,
                    1,
                )
                .is_err()
            )
        })
    }

    #[test]
    fn the_masses_are_those_of_the_extruded_area() -> Result<(), AssertionError> {
        let discretization = discretization(&square(16));
        let number_of_nodes = discretization.coordinates().len();
        let reference = discretization.coordinates().clone();
        let block =
            Block::from(((), discretization)).with_density(Density::kilograms_per_cubic_meter(7.0));
        let mut masses = NodalLumpedMasses::zero(number_of_nodes);
        block.nodal_lumped_masses_into(&reference, &mut masses);
        let total: f64 = masses.iter().map(|mass| mass.value()).sum();
        Assert::default().eq_within_tols(total, &(7.0 * THICKNESS))
    }

    #[test]
    fn solve_recovers_an_affine_field_exactly_with_tractions() -> Result<(), AssertionError> {
        let mesh = square(16);
        let discretization = discretization(&mesh);
        let reference = discretization.coordinates().clone();
        let number_of_nodes = reference.len();
        let boundary: Vec<usize> = (0..number_of_nodes)
            .filter(|&node| {
                (0..2).any(|c| {
                    let x = reference[node][c].value();
                    x < 1e-12 || x > 1.0 - 1e-12
                })
            })
            .collect();
        assert!(boundary.len() < number_of_nodes, "no interior seed");
        let held = boundary.iter().fold(
            Rows::<Solid<2>>::new(Enforcement::Multipliers),
            |rows, &node| {
                let target = &deformation_gradient() * &reference[node];
                (0..2).fold(rows, |rows, c| {
                    rows.hold(2 * node + c, Prescription::Absolute(target[c].value()))
                })
            },
        );
        let stress = constitutive_model()
            .first_piola_kirchhoff_stress(&embedded())
            .unwrap();
        let mut external = NodalForcesSolid::<2>::zero(number_of_nodes);
        (0..2)
            .flat_map(|axis| [(axis, 0.0, -1.0), (axis, 1.0, 1.0)])
            .for_each(|(axis, side, sign)| {
                let faces: Vec<Vec<usize>> = mesh
                    .exterior_faces()
                    .into_iter()
                    .filter(|face| {
                        face.iter().all(|&node| {
                            (mesh.coordinates()[node][axis].value() - side).abs() < 1e-12
                        })
                    })
                    .collect();
                let traction =
                    TensorRank1::<2, Current, _>::from(from_fn(|i| sign * stress[i][axis].value()));
                external += &discretization.traction(&mesh, &faces, &traction).unwrap();
            });
        let block = Block::from((PlaneStrain(constitutive_model()), discretization.clone()));
        let model = discretization.model(PlaneStrain(constitutive_model()));
        let loads = Loads::<Solid<2>>::new()
            .nodal_forces(model.coordinates(), external)
            .unwrap();
        let coordinates = Root::root(&model, &held, &loads, NewtonRaphson::default())?;
        (0..number_of_nodes).try_for_each(|node| {
            Assert::default().eq_within_tols(
                &coordinates[node],
                &(&deformation_gradient() * &reference[node]),
            )
        })?;
        block
            .deformation_gradients(&coordinates)
            .iter()
            .try_for_each(|gradient| Assert::default().eq_within_tols(gradient, &embedded()))
    }
}
