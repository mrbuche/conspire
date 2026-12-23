use super::Penalty;
use crate::{
    constitutive::solid::{elastic::Elastic, hyperelastic::NeoHookean},
    domain::{
        ElementModel, Minimize, Model, NodalCoordinates, NodalVelocities, Root,
        boundary::{Conservative, Enforcement, Load, LoadStiffness, Loads, Rows, Solid},
        lumping::Lumped,
        qmm::{Discretization, Support, block::Block, test::cube},
        solid::{
            NodalForcesSolid, NodalStiffnessesSolid,
            dynamics::{ElasticExplicitDynamics, ElasticImplicitDynamics, Execution, Stability},
            time_scale::TimeScaleElements,
        },
        stability::{Checked, Unchecked},
    },
    geometry::mesh::Mesh,
    math::{
        EPSILON, Quantity, Tensor,
        assert::{Assert, AssertionError, perturbation},
        integrate::{IntegrationError, Newmark, VelocityVerlet},
        optimize::NewtonRaphson,
    },
    mechanics::{DeformationGradient, ReferenceCoordinate, Traction},
    units::{Density, Length, Stress, StressPerLength, Time},
};
use core::array::from_fn;

fn constitutive_model() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn deformation_gradient() -> DeformationGradient {
    [[1.1, 0.05, 0.0], [0.0, 0.9, 0.02], [-0.03, 0.0, 1.2]].into()
}

fn displacement(axis: usize) -> impl Fn(&ReferenceCoordinate<3>) -> Quantity<Length> {
    move |reference| {
        Quantity::new((&deformation_gradient() * reference)[axis].value() - reference[axis].value())
    }
}

fn discretization(mesh: &Mesh<3>) -> Discretization {
    let support = |spacing, reach| Support {
        spacing: Quantity::new(spacing),
        reach,
    };
    Discretization::new(mesh, support(0.4, 2.6), support(0.2, 3.6), 3, 1).unwrap()
}

fn stiffness(value: f64) -> Quantity<StressPerLength> {
    Quantity::new(value)
}

fn penalties(discretization: &Discretization, mesh: &Mesh<3>, value: f64) -> [Penalty<3>; 3] {
    from_fn(|axis| {
        discretization
            .penalty(
                mesh,
                &mesh.exterior_faces(),
                axis,
                displacement(axis),
                stiffness(value),
            )
            .unwrap()
    })
}

fn affine(discretization: &Discretization) -> NodalCoordinates<3> {
    discretization
        .coordinates()
        .iter()
        .map(|reference| &deformation_gradient() * reference)
        .collect()
}

fn perturbed(discretization: &Discretization) -> NodalCoordinates<3> {
    let mut coordinates = affine(discretization);
    coordinates[1][0] += Quantity::new(0.03);
    coordinates[2][1] -= Quantity::new(0.02);
    coordinates
}

fn tractions(discretization: &Discretization, mesh: &Mesh<3>) -> NodalForcesSolid<3> {
    let stress = constitutive_model()
        .first_piola_kirchhoff_stress(&deformation_gradient())
        .unwrap();
    let mut external = NodalForcesSolid::<3>::zero(discretization.coordinates().len());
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
            external += &discretization.traction(mesh, &faces, &traction).unwrap();
        });
    external
}

fn error(value: f64) -> f64 {
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let expected = affine(&discretization);
    let [x, y, z] = penalties(&discretization, &mesh, value);
    let loads = Loads::<Solid<3>>::new().with(x).with(y).with(z);
    let model = discretization.model(constitutive_model());
    let coordinates = Root::root(
        &model,
        &Rows::<Solid<3>>::new(Enforcement::Elimination),
        &loads,
        NewtonRaphson::default(),
    )
    .unwrap();
    coordinates
        .iter()
        .zip(expected.iter())
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).value().abs()))
        .fold(0.0, f64::max)
}

#[test]
fn forces_and_stiffness_are_derivatives_of_the_energy() -> Result<(), AssertionError> {
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let [penalty, ..] = penalties(&discretization, &mesh, 10.0);
    let coordinates = perturbed(&discretization);
    let number_of_nodes = coordinates.len();
    let forces = |coordinates: &NodalCoordinates<3>| {
        let mut forces = NodalForcesSolid::<3>::zero(number_of_nodes);
        penalty.subtract_from(coordinates, &mut forces).unwrap();
        forces
    };
    let mut tangent = NodalStiffnessesSolid::<3>::zero(number_of_nodes);
    penalty
        .add_stiffness_to(&coordinates, &mut tangent)
        .unwrap();
    let mut finite_difference = NodalStiffnessesSolid::<3>::zero(number_of_nodes);
    let base = forces(&coordinates);
    (0..number_of_nodes).try_for_each(|node_b| {
        (0..3).try_for_each(|j| {
            let mut plus = coordinates.clone();
            plus[node_b][j] += perturbation::<Length>(0.5 * EPSILON);
            let mut minus = coordinates.clone();
            minus[node_b][j] -= perturbation::<Length>(0.5 * EPSILON);
            let energy = (penalty.potential_energy(&plus).unwrap()
                - penalty.potential_energy(&minus).unwrap())
                / perturbation::<Length>(EPSILON);
            Assert::default().eq_within_fd_tol(base[node_b][j], &energy)?;
            let (forces_plus, forces_minus) = (forces(&plus), forces(&minus));
            (0..number_of_nodes).for_each(|node_a| {
                (0..3).for_each(|i| {
                    finite_difference[node_a][node_b][i][j] = (forces_plus[node_a][i]
                        - forces_minus[node_a][i])
                        / perturbation::<Length>(EPSILON);
                })
            });
            Ok::<_, AssertionError>(())
        })
    })?;
    Assert::default().eq_within_fd_tol(&tangent, &finite_difference)
}

#[test]
fn the_error_of_an_affine_field_falls_as_the_stiffness_grows() {
    let errors = [1e2, 1e3, 1e4].map(error);
    assert!(errors[1] < errors[0] / 5.0, "{errors:?}");
    assert!(errors[2] < errors[1] / 5.0, "{errors:?}");
}

#[test]
fn an_affine_field_is_exact_with_its_tractions_at_any_stiffness() -> Result<(), AssertionError> {
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let expected = affine(&discretization);
    let [x, y, z] = penalties(&discretization, &mesh, 100.0);
    let external = tractions(&discretization, &mesh);
    let model = discretization.model(constitutive_model());
    let loads = Loads::<Solid<3>>::new()
        .nodal_forces(model.coordinates(), external)
        .unwrap()
        .with(x)
        .with(y)
        .with(z);
    let coordinates = Root::root(
        &model,
        &Rows::<Solid<3>>::new(Enforcement::Elimination),
        &loads,
        NewtonRaphson::default(),
    )?;
    coordinates
        .iter()
        .zip(expected.iter())
        .try_for_each(|(a, b)| Assert::default().eq_within_tols(a, b))
}

#[test]
fn minimizing_agrees_with_solving() -> Result<(), AssertionError> {
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let loads = || {
        let [x, y, z] = penalties(&discretization, &mesh, 1e3);
        Loads::<Solid<3>>::new().with(x).with(y).with(z)
    };
    let free = Rows::<Solid<3>>::new(Enforcement::Elimination);
    let model: Model<Block<NeoHookean>, 3> = discretization.clone().model(constitutive_model());
    let by_root = Root::root(&model, &free, &loads(), NewtonRaphson::default())?;
    let by_minimize = Minimize::minimize(&model, &free, &loads(), NewtonRaphson::default())?;
    by_root
        .iter()
        .zip(by_minimize.iter())
        .try_for_each(|(a, b)| {
            Assert {
                abs_tol: 1e-9,
                rel_tol: 1e-9,
                ..Default::default()
            }
            .eq_within_tols(a, b)
        })
}

#[test]
fn a_stiffness_that_is_not_positive_or_a_component_out_of_range_is_an_error() {
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let penalty = |faces: &[Vec<usize>], axis, value| {
        discretization.penalty(&mesh, faces, axis, displacement(0), stiffness(value))
    };
    let faces = mesh.exterior_faces();
    [0.0, -1.0, f64::NAN].into_iter().for_each(|value| {
        assert_eq!(
            penalty(&faces, 0, value).unwrap_err(),
            "the stiffness of a penalty must be positive"
        )
    });
    assert_eq!(
        penalty(&faces, 3, 1.0).unwrap_err(),
        "the component of a penalty must be of one of the dimensions"
    );
    assert!(penalty(&[vec![0, 1]], 0, 1.0).is_err());
}

#[test]
fn an_implicit_motion_stays_at_the_affine_field_that_the_loads_hold() -> Result<(), AssertionError>
{
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let expected = affine(&discretization);
    let [x, y, z] = penalties(&discretization, &mesh, 100.0);
    let external = tractions(&discretization, &mesh);
    let coordinates = discretization.coordinates().clone();
    let block = Block::from((constitutive_model(), discretization))
        .with_density(Density::kilograms_per_cubic_meter(1.0));
    let model: Model<_, 3> = (block, coordinates).into();
    let loads = Loads::<Solid<3>>::new()
        .nodal_forces(model.coordinates(), external)
        .unwrap()
        .with(x)
        .with(y)
        .with(z);
    let number_of_nodes = expected.len();
    let velocities: NodalVelocities<3> = vec![[0.0; 3]; number_of_nodes].into();
    let (_, coordinates, ..) = ElasticImplicitDynamics::integrate(
        &model,
        Lumped,
        &Newmark::new(Time::seconds(1e-2)),
        NewtonRaphson::default(),
        &[Time::seconds(0.0), Time::seconds(0.1)],
        (expected.clone(), velocities),
        &loads,
        &Rows::<Solid<3>>::new(Enforcement::Elimination),
    )?;
    coordinates[coordinates.len() - 1]
        .iter()
        .zip(expected.iter())
        .try_for_each(|(a, b)| Assert::default().eq_within_tols(a, b))
}

fn release<S>(stability: S, fraction: f64) -> Result<f64, IntegrationError>
where
    S: Stability<Model<Block<NeoHookean, Quantity<Density>>, 3>, Lumped, 3>,
{
    let mesh = cube(8);
    let discretization = discretization(&mesh);
    let expected = affine(&discretization);
    let [x, y, z] = penalties(&discretization, &mesh, 1e4);
    let external = tractions(&discretization, &mesh);
    let reference = discretization.coordinates().clone();
    let block = Block::from((constitutive_model(), discretization))
        .with_density(Density::kilograms_per_cubic_meter(1.0));
    let model: Model<_, 3> = (block, reference.clone()).into();
    let loads = Loads::<Solid<3>>::new()
        .nodal_forces(model.coordinates(), external)
        .unwrap()
        .with(x)
        .with(y)
        .with(z);
    let step = model
        .fastest_time_scale(&reference, &expected)
        .unwrap()
        .in_seconds();
    let mut initial = expected.clone();
    initial[0][0] += Quantity::new(1e-4);
    let velocities: NodalVelocities<3> = vec![[0.0; 3]; expected.len()].into();
    let (_, coordinates, ..) = ElasticExplicitDynamics::integrate(
        &model,
        Execution::Serial,
        stability,
        Lumped,
        &VelocityVerlet::new(Time::seconds(fraction * step)),
        &[Time::seconds(0.0), Time::seconds(100.0 * step)],
        (initial, velocities),
        &loads,
        &Rows::<Solid<3>>::new(Enforcement::Elimination),
    )?;
    Ok(coordinates
        .iter()
        .flat_map(|coordinates| coordinates.iter().zip(expected.iter()))
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).value().abs()))
        .fold(0.0, |largest: f64, distance| {
            if distance.is_nan() {
                f64::INFINITY
            } else {
                largest.max(distance)
            }
        }))
}

const CHECKED: Checked = Checked {
    safety: 0.9,
    interval: 1,
};

#[test]
fn a_checked_explicit_motion_rejects_a_step_of_the_body_alone_with_a_stiff_penalty() {
    let error = format!("{:?}", release(CHECKED, 1.0).unwrap_err());
    assert!(error.contains("exceeds the stability limit"), "{error}");
}

#[test]
fn a_checked_explicit_motion_with_a_stiff_penalty_is_stable() {
    let farthest = release(CHECKED, 0.07).unwrap();
    assert!(farthest < 1e-2, "{farthest}");
}

#[test]
fn a_step_of_the_body_alone_is_unstable_with_a_stiff_penalty() {
    assert!(release(Unchecked, 1.0).map_or(true, |farthest| farthest > 1.0));
}

mod planar {
    use super::*;
    use crate::domain::qmm::Planar;
    use crate::{constitutive::solid::PlaneStrain, domain::qmm::test::square};

    #[test]
    fn an_affine_field_in_plane_strain_is_approached_as_the_stiffness_grows() {
        let mesh = square(16);
        let support = |spacing, reach| Support {
            spacing: Quantity::new(spacing),
            reach,
        };
        let discretization = Planar::new(
            &mesh,
            Quantity::new(0.5),
            support(0.3, 2.6),
            support(0.15, 3.6),
            3,
            1,
        )
        .unwrap();
        let held = |reference: &ReferenceCoordinate<2>, axis: usize| {
            [[1.1, 0.05], [-0.03, 0.9]][axis][0] * reference[0].value()
                + [[1.1, 0.05], [-0.03, 0.9]][axis][1] * reference[1].value()
                - reference[axis].value()
        };
        let error = |value: f64| {
            let [x, y] = from_fn(|axis| {
                discretization
                    .penalty(
                        &mesh,
                        &mesh.exterior_faces(),
                        axis,
                        |reference| Quantity::new(held(reference, axis)),
                        stiffness(value),
                    )
                    .unwrap()
            });
            let loads = Loads::<Solid<2>>::new().with(x).with(y);
            let model = discretization
                .clone()
                .model(PlaneStrain(constitutive_model()));
            let coordinates = Root::root(
                &model,
                &Rows::<Solid<2>>::new(Enforcement::Elimination),
                &loads,
                NewtonRaphson::default(),
            )
            .unwrap();
            coordinates
                .iter()
                .zip(discretization.coordinates().iter())
                .flat_map(|(coordinate, reference)| {
                    (0..2).map(move |c| {
                        (coordinate[c].value() - reference[c].value() - held(reference, c)).abs()
                    })
                })
                .fold(0.0, f64::max)
        };
        let errors = [1e2, 1e3, 1e4].map(error);
        assert!(errors[1] < errors[0] / 5.0, "{errors:?}");
        assert!(errors[2] < errors[1] / 5.0, "{errors:?}");
    }
}
