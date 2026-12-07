use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{
        boundary::{Loads, Solid},
        solid::{dynamics::test::fixed_dofs, loads::DeadLoad},
    },
    fem::{
        Model, NodalAccelerations, NodalCoordinates, NodalReferenceCoordinates, NodalVelocities,
        block::Block,
        boundary::{Enforcement, Rows},
        element::linear::Tetrahedron,
        solid::{
            Consistent, ElasticExplicitDynamics, Execution, Lumped, MassChoice, NodalForcesSolid,
            Unchecked, elastic::ElasticElements,
        },
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
        optimize::Prescription,
    },
    units::{Density, Energy, Mass, STANDARD_GRAVITY, Stress},
};

const DENSITY: Quantity<Density> = Density::kilograms_per_cubic_meter(7.8e3);

const COORDINATES: [[f64; 3]; 5] = [
    [0.1, 0.2, 0.0],
    [1.3, 0.1, 0.2],
    [0.2, 0.9, 0.1],
    [0.3, 0.4, 1.2],
    [1.5, 1.4, 1.3],
];

type B = Block<NeoHookean, Tetrahedron<4>, 4, 3, 4, 4, Quantity<Density>>;

fn model() -> Model<B, 3> {
    let reference = NodalReferenceCoordinates::from(COORDINATES);
    (
        B::from((
            NeoHookean {
                shear_modulus: Stress::pascals(3.0e9),
                bulk_modulus: Stress::pascals(13.0e9),
            },
            DENSITY,
            vec![[0, 1, 2, 3], [1, 2, 3, 4]],
            &reference,
        )),
        reference,
    )
        .into()
}

fn uniform_velocities(velocity: [f64; 3]) -> NodalVelocities<3> {
    COORDINATES.map(|_| velocity).into()
}

fn weights<T, C>(model: &Model<T, 3>, mass: C) -> Loads<Solid<3>, ((), DeadLoad)>
where
    C: MassChoice<Model<T, 3>, 3>,
{
    Loads::<Solid<3>>::new()
        .body_acceleration(model, mass, &gravity()[0])
        .unwrap()
}

fn unbalanced(forces: &NodalForcesSolid<3>) -> NodalForcesSolid<3> {
    forces.iter().map(|force| -force).collect()
}

fn gravity() -> NodalAccelerations<3> {
    COORDINATES
        .map(|_| [0.0, 0.0, -STANDARD_GRAVITY.in_meters_per_second_squared()])
        .into()
}

fn noise_tolerant() -> Assert {
    Assert {
        abs_tol: 1e-6,
        rel_tol: 1e-6,
        ..Assert::default()
    }
}

mod kinetic_energy {
    use super::*;
    fn expected(speed: f64, mass: Quantity<Mass>) -> Quantity<Energy> {
        Energy::joules(0.5 * mass.in_kilograms() * speed * speed)
    }
    #[test]
    fn of_a_uniform_motion_is_half_the_mass_times_the_speed_squared() -> Result<(), AssertionError>
    {
        let model = model();
        let velocities = uniform_velocities([3.0, 0.0, 4.0]);
        let mass = model.nodal_lumped_masses().iter().copied().sum();
        Assert::default().eq_within_tols(
            model.nodal_lumped_masses().kinetic_energy(&velocities),
            &expected(5.0, mass),
        )?;
        Assert::default().eq_within_tols(
            model.nodal_masses().kinetic_energy(&velocities),
            &expected(5.0, mass),
        )
    }
}

mod inertial_forces {
    use super::*;
    #[test]
    fn consistent_and_lumped_agree_on_a_uniform_acceleration() -> Result<(), AssertionError> {
        let model = model();
        Assert::default().eq_within_tols(
            model.nodal_lumped_masses().inertial_forces(&gravity()),
            &model.nodal_masses().inertial_forces(&gravity()),
        )
    }
}

mod accelerations {
    use super::*;
    #[test]
    fn a_body_in_its_reference_configuration_falls_with_gravity() -> Result<(), AssertionError> {
        let model = model();
        let masses = model.nodal_lumped_masses();
        let weights = weights(&model, Lumped);
        let accelerations = model.nodal_accelerations(
            &NodalCoordinates::from(COORDINATES),
            crate::units::Time::seconds(0.0),
            &weights,
            &masses,
        )?;
        noise_tolerant().eq_within_tols(&accelerations, &gravity())
    }
    #[test]
    fn internal_forces_decelerate_what_they_resist() -> Result<(), AssertionError> {
        let model = model();
        let masses = model.nodal_lumped_masses();
        let mut stretched = COORDINATES;
        stretched[4][0] += 0.1;
        let stretched = NodalCoordinates::from(stretched);
        let internal = model.nodal_forces(&stretched)?;
        let accelerations = model.nodal_accelerations(
            &stretched,
            crate::units::Time::seconds(0.0),
            &(),
            &masses,
        )?;
        let balance = masses.inertial_forces(&accelerations) + &internal;
        noise_tolerant().zero_within_tols(&balance)
    }
}

mod consistent_accelerations {
    use super::*;
    use crate::fem::solid::mass::InverseMass;
    #[test]
    fn solving_with_the_mass_undoes_applying_it() -> Result<(), AssertionError> {
        let masses = model().nodal_masses();
        let accelerations = NodalAccelerations::from(vec![
            [1.0, -2.0, 3.0],
            [0.5, 0.1, -STANDARD_GRAVITY.in_meters_per_second_squared()],
            [4.0, 4.0, 4.0],
            [-1.0, 0.0, 2.0],
            [7.0, -3.0, 0.25],
        ]);
        let forces = masses.inertial_forces(&accelerations);
        let recovered = masses.factor()?.nodal_accelerations(&unbalanced(&forces));
        Assert {
            abs_tol: 1e-9,
            rel_tol: 1e-9,
            ..Assert::default()
        }
        .eq_within_tols(&recovered, &accelerations)
    }
    #[test]
    fn a_body_in_its_reference_configuration_falls_with_gravity() -> Result<(), AssertionError> {
        let model = model();
        let masses = model.nodal_masses();
        let weights = weights(&model, Consistent);
        let accelerations = model.nodal_accelerations(
            &NodalCoordinates::from(COORDINATES),
            crate::units::Time::seconds(0.0),
            &weights,
            &masses.factor()?,
        )?;
        noise_tolerant().eq_within_tols(&accelerations, &gravity())
    }
}

mod integrate {
    use super::*;
    use crate::{
        fem::solid::hyperelastic::HyperelasticElements, math::integrate::VelocityVerlet,
        units::Time,
    };
    const STEPS: usize = 100;
    fn integrator(dt: f64) -> VelocityVerlet {
        VelocityVerlet::new(Time::seconds(dt))
    }
    fn time(dt: f64) -> [Quantity<Time>; 2] {
        [Time::seconds(0.0), Time::seconds(STEPS as f64 * dt)]
    }
    #[test]
    fn a_free_body_in_uniform_motion_translates_uniformly() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-4);
        let (times, coordinates, ..) = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            &integrator(dt),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, -1.0, 2.0]),
            ),
            &(),
            &fixed_dofs(&[]),
        )?;
        let elapsed = times[times.len() - 1].in_seconds();
        let expected =
            COORDINATES.map(|[x, y, z]| [x + 3.0 * elapsed, y - 1.0 * elapsed, z + 2.0 * elapsed]);
        noise_tolerant().eq_within_tols(
            &coordinates[coordinates.len() - 1],
            &NodalCoordinates::from(expected),
        )
    }
    #[test]
    fn nodes_moved_with_the_body_leave_it_in_uniform_motion() -> Result<(), AssertionError> {
        use crate::{
            fem::boundary::{BoundaryConditions, ConstrainAt, Displacement},
            units::Length,
        };
        let (model, dt) = (model(), 1e-4);
        let conditions = BoundaryConditions::<Solid<3>>::new()
            .prescribe_nodes_with(Displacement::<0>, 0..3, |time| {
                Length::meters(3.0 * time.value())
            })
            .prescribe_nodes_with(Displacement::<1>, 0..3, |time| {
                Length::meters(-time.value())
            })
            .prescribe_nodes_with(Displacement::<2>, 0..3, |time| {
                Length::meters(2.0 * time.value())
            });
        let (times, coordinates, ..) = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            &integrator(dt),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, -1.0, 2.0]),
            ),
            &(),
            &conditions,
        )?;
        let elapsed = times[times.len() - 1].in_seconds();
        let expected =
            COORDINATES.map(|[x, y, z]| [x + 3.0 * elapsed, y - 1.0 * elapsed, z + 2.0 * elapsed]);
        noise_tolerant().eq_within_tols(
            &coordinates[coordinates.len() - 1],
            &NodalCoordinates::from(expected),
        )
    }
    #[test]
    fn a_free_body_falls_with_gravity() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-4);
        let weights = weights(&model, Lumped);
        let (times, coordinates, velocities, accelerations) = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            &integrator(dt),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([0.0; 3]),
            ),
            &weights,
            &fixed_dofs(&[]),
        )?;
        let (elapsed, g) = (
            times[times.len() - 1].in_seconds(),
            STANDARD_GRAVITY.in_meters_per_second_squared(),
        );
        assert_eq!(times.len(), STEPS + 1);
        assert_eq!(coordinates.len(), STEPS + 1);
        noise_tolerant().eq_within_tols(
            &coordinates[STEPS],
            &NodalCoordinates::from(
                COORDINATES.map(|[x, y, z]| [x, y, z - 0.5 * g * elapsed * elapsed]),
            ),
        )?;
        noise_tolerant().eq_within_tols(
            &velocities[STEPS],
            &uniform_velocities([0.0, 0.0, -g * elapsed]),
        )?;
        noise_tolerant().eq_within_tols(&accelerations[STEPS], &gravity())
    }
    #[test]
    fn fixed_degrees_of_freedom_do_not_move() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-4);
        let weights = weights(&model, Lumped);
        let (_, coordinates, velocities, accelerations) = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            &integrator(dt),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, 0.0, 4.0]),
            ),
            &weights,
            &fixed_dofs(&[0, 1, 2, 5]),
        )?;
        let last = &coordinates[STEPS];
        assert_eq!(last[0], NodalCoordinates::from(COORDINATES)[0]);
        assert_eq!(last[1][2], NodalCoordinates::from(COORDINATES)[1][2]);
        assert_eq!(velocities[STEPS][0], [0.0; 3].into());
        assert_eq!(accelerations[STEPS][0], [0.0; 3].into());
        assert_ne!(last[3], NodalCoordinates::from(COORDINATES)[3]);
        Ok(())
    }
    #[test]
    fn the_total_energy_of_a_released_stretch_is_conserved() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-6);
        let masses = model.nodal_lumped_masses();
        let mut stretched = COORDINATES;
        stretched[4][0] += 0.01;
        let stretched = NodalCoordinates::from(stretched);
        let (_, coordinates, velocities, _) = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            &integrator(dt),
            &[Time::seconds(0.0), Time::seconds(2000.0 * dt)],
            (stretched, uniform_velocities([0.0; 3])),
            &(),
            &fixed_dofs(&[]),
        )?;
        let energy = |step: usize| -> Quantity<Energy> {
            masses.kinetic_energy(&velocities[step])
                + model.helmholtz_free_energy(&coordinates[step]).unwrap()
        };
        let initial = energy(0);
        assert!(initial.in_joules() > 0.0);
        assert!(velocities[2000].iter().any(|v| v.norm().value() > 0.0));
        (0..=2000).try_for_each(|step| {
            Assert {
                abs_tol: 0.0,
                rel_tol: 1e-3,
                ..Assert::default()
            }
            .eq_within_tols(energy(step), &initial)
        })
    }
    #[test]
    fn constraints_held_by_multipliers_are_not_supported() {
        let (model, dt) = (model(), 1e-4);
        let result = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            &integrator(dt),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([0.0; 3]),
            ),
            &(),
            &Rows::<Solid<3>>::new(Enforcement::Multipliers).hold(0, Prescription::Initial),
        );
        assert!(result.is_err());
    }
}

mod integrate_implicit {
    use super::*;
    use crate::{
        fem::solid::{ElasticImplicitDynamics, hyperelastic::HyperelasticElements},
        math::{
            integrate::{Newmark, VelocityVerlet},
            optimize::{NewtonRaphson, Tolerances},
        },
        units::Time,
    };
    const STEPS: usize = 10;
    fn solver() -> NewtonRaphson {
        NewtonRaphson {
            abs_tol: Tolerances {
                constraint: 1e-12,
                residual: 1.0,
            },
            rel_tol: Some(Quantity::new(1e-6)),
            ..Default::default()
        }
    }
    fn integrator(dt: f64) -> Newmark {
        Newmark::new(Time::seconds(dt))
    }
    fn time(dt: f64) -> [Quantity<Time>; 2] {
        [Time::seconds(0.0), Time::seconds(STEPS as f64 * dt)]
    }
    #[test]
    fn a_free_body_in_uniform_motion_translates_uniformly() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-3);
        let (times, coordinates, ..) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, -1.0, 2.0]),
            ),
            &(),
            &fixed_dofs(&[]),
        )?;
        let elapsed = times[times.len() - 1].in_seconds();
        let expected =
            COORDINATES.map(|[x, y, z]| [x + 3.0 * elapsed, y - 1.0 * elapsed, z + 2.0 * elapsed]);
        noise_tolerant().eq_within_tols(
            &coordinates[coordinates.len() - 1],
            &NodalCoordinates::from(expected),
        )
    }
    #[test]
    fn nodes_moved_with_the_body_leave_it_in_uniform_motion() -> Result<(), AssertionError> {
        use crate::{
            fem::boundary::{BoundaryConditions, ConstrainAt, Displacement},
            units::Length,
        };
        let (model, dt) = (model(), 1e-3);
        let conditions = BoundaryConditions::<Solid<3>>::new()
            .prescribe_nodes_with(Displacement::<0>, 0..3, |time| {
                Length::meters(3.0 * time.value())
            })
            .prescribe_nodes_with(Displacement::<1>, 0..3, |time| {
                Length::meters(-time.value())
            })
            .prescribe_nodes_with(Displacement::<2>, 0..3, |time| {
                Length::meters(2.0 * time.value())
            });
        let (times, coordinates, velocities, accelerations) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, -1.0, 2.0]),
            ),
            &(),
            &conditions,
        )?;
        let elapsed = times[times.len() - 1].in_seconds();
        let expected =
            COORDINATES.map(|[x, y, z]| [x + 3.0 * elapsed, y - 1.0 * elapsed, z + 2.0 * elapsed]);
        noise_tolerant().eq_within_tols(
            &coordinates[coordinates.len() - 1],
            &NodalCoordinates::from(expected),
        )?;
        noise_tolerant().eq_within_tols(
            &velocities[velocities.len() - 1],
            &uniform_velocities([3.0, -1.0, 2.0]),
        )?;
        noise_tolerant().eq_within_tols(
            &accelerations[accelerations.len() - 1],
            &NodalAccelerations::zero(COORDINATES.len()),
        )
    }
    #[test]
    fn a_free_body_falls_with_gravity() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-3);
        let weights = weights(&model, Lumped);
        let (times, coordinates, velocities, accelerations) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([0.0; 3]),
            ),
            &weights,
            &fixed_dofs(&[]),
        )?;
        let (elapsed, g) = (
            times[times.len() - 1].in_seconds(),
            STANDARD_GRAVITY.in_meters_per_second_squared(),
        );
        assert_eq!(coordinates.len(), STEPS + 1);
        noise_tolerant().eq_within_tols(
            &coordinates[STEPS],
            &NodalCoordinates::from(
                COORDINATES.map(|[x, y, z]| [x, y, z - 0.5 * g * elapsed * elapsed]),
            ),
        )?;
        noise_tolerant().eq_within_tols(
            &velocities[STEPS],
            &uniform_velocities([0.0, 0.0, -g * elapsed]),
        )?;
        noise_tolerant().eq_within_tols(&accelerations[STEPS], &gravity())
    }
    #[test]
    fn fixed_degrees_of_freedom_do_not_move() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-3);
        let weights = weights(&model, Lumped);
        let (_, coordinates, velocities, accelerations) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, 0.0, 4.0]),
            ),
            &weights,
            &fixed_dofs(&[0, 1, 2, 5]),
        )?;
        let last = &coordinates[STEPS];
        assert_eq!(last[0], NodalCoordinates::from(COORDINATES)[0]);
        assert_eq!(last[1][2], NodalCoordinates::from(COORDINATES)[1][2]);
        assert_eq!(velocities[STEPS][0], [0.0; 3].into());
        assert_eq!(accelerations[STEPS][0], [0.0; 3].into());
        assert_ne!(last[3], NodalCoordinates::from(COORDINATES)[3]);
        Ok(())
    }
    #[test]
    fn a_released_stretch_follows_the_explicit_motion() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 2e-5);
        let mut stretched = COORDINATES;
        stretched[4][0] += 0.01;
        let state = || {
            (
                NodalCoordinates::from(stretched),
                uniform_velocities([0.0; 3]),
            )
        };
        let interval = [Time::seconds(0.0), Time::seconds(100.0 * dt)];
        let (_, implicit, ..) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &interval,
            state(),
            &(),
            &fixed_dofs(&[]),
        )?;
        let (_, explicit, ..) = ElasticExplicitDynamics::integrate(
            &model,
            Execution::Serial,
            Unchecked,
            Lumped,
            &VelocityVerlet::new(Time::seconds(dt)),
            &interval,
            state(),
            &(),
            &fixed_dofs(&[]),
        )?;
        let moved = (implicit[100][4][0] - implicit[0][4][0]).norm().value();
        assert!(moved > 0.0);
        Assert {
            abs_tol: 1e-2 * moved,
            rel_tol: 1e-2,
            ..Assert::default()
        }
        .eq_within_tols(&implicit[100], &explicit[100])
    }
    #[test]
    fn the_energy_stays_bounded_far_beyond_the_explicit_limit() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-4);
        let masses = model.nodal_lumped_masses();
        let mut stretched = COORDINATES;
        stretched[4][0] += 0.01;
        let steps = 200;
        let (_, coordinates, velocities, _) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &[Time::seconds(0.0), Time::seconds(steps as f64 * dt)],
            (
                NodalCoordinates::from(stretched),
                uniform_velocities([0.0; 3]),
            ),
            &(),
            &fixed_dofs(&[]),
        )?;
        let energy = |step: usize| -> Quantity<Energy> {
            masses.kinetic_energy(&velocities[step])
                + model.helmholtz_free_energy(&coordinates[step]).unwrap()
        };
        let initial = energy(0);
        assert!(initial.in_joules() > 0.0);
        (0..=steps).try_for_each(|step| {
            Assert {
                abs_tol: 0.0,
                rel_tol: 1e-2,
                ..Assert::default()
            }
            .eq_within_tols(energy(step), &initial)
        })
    }
    #[test]
    fn consistent_masses_let_a_free_body_fall_with_gravity() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-3);
        let weights = weights(&model, Consistent);
        let (times, coordinates, _, accelerations) = ElasticImplicitDynamics::integrate(
            &model,
            Consistent,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([0.0; 3]),
            ),
            &weights,
            &fixed_dofs(&[]),
        )?;
        let (elapsed, g) = (
            times[times.len() - 1].in_seconds(),
            STANDARD_GRAVITY.in_meters_per_second_squared(),
        );
        noise_tolerant().eq_within_tols(
            &coordinates[STEPS],
            &NodalCoordinates::from(
                COORDINATES.map(|[x, y, z]| [x, y, z - 0.5 * g * elapsed * elapsed]),
            ),
        )?;
        noise_tolerant().eq_within_tols(&accelerations[STEPS], &gravity())
    }
    #[test]
    fn lumped_and_consistent_masses_give_the_same_fall() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-3);
        macro_rules! fall {
            ($masses:expr) => {{
                let (_, coordinates, ..) = ElasticImplicitDynamics::integrate(
                    &model,
                    $masses,
                    &integrator(dt),
                    solver(),
                    &time(dt),
                    (
                        NodalCoordinates::from(COORDINATES),
                        uniform_velocities([0.0; 3]),
                    ),
                    &weights(&model, $masses),
                    &fixed_dofs(&[]),
                )?;
                coordinates[STEPS].clone()
            }};
        }
        noise_tolerant().eq_within_tols(&fall!(Lumped), &fall!(Consistent))
    }
    #[test]
    fn consistent_masses_hold_fixed_degrees_of_freedom() -> Result<(), AssertionError> {
        let (model, dt) = (model(), 1e-3);
        let weights = weights(&model, Consistent);
        let (_, coordinates, velocities, accelerations) = ElasticImplicitDynamics::integrate(
            &model,
            Consistent,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, 0.0, 4.0]),
            ),
            &weights,
            &fixed_dofs(&[0, 1, 2, 5]),
        )?;
        let last = &coordinates[STEPS];
        assert_eq!(last[0], NodalCoordinates::from(COORDINATES)[0]);
        assert_eq!(last[1][2], NodalCoordinates::from(COORDINATES)[1][2]);
        assert_eq!(velocities[STEPS][0], [0.0; 3].into());
        assert_eq!(accelerations[STEPS][0], [0.0; 3].into());
        assert_ne!(last[3], NodalCoordinates::from(COORDINATES)[3]);
        Ok(())
    }
    #[test]
    fn a_released_stretch_follows_the_explicit_motion_with_consistent_masses()
    -> Result<(), AssertionError> {
        let (model, dt) = (model(), 5e-6);
        let mut stretched = COORDINATES;
        stretched[4][0] += 0.01;
        let state = || {
            (
                NodalCoordinates::from(stretched),
                uniform_velocities([0.0; 3]),
            )
        };
        let interval = [Time::seconds(0.0), Time::seconds(400.0 * dt)];
        let (_, implicit, ..) = ElasticImplicitDynamics::integrate(
            &model,
            Consistent,
            &integrator(dt),
            solver(),
            &interval,
            state(),
            &(),
            &fixed_dofs(&[]),
        )?;
        let (_, explicit, ..) = ElasticExplicitDynamics::integrate(
            &model,
            Execution::Serial,
            Unchecked,
            Consistent,
            &VelocityVerlet::new(Time::seconds(dt)),
            &interval,
            state(),
            &(),
            &fixed_dofs(&[]),
        )?;
        let (_, lumped, ..) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &interval,
            state(),
            &(),
            &fixed_dofs(&[]),
        )?;
        let moved = (implicit[400][4][0] - implicit[0][4][0]).norm().value();
        Assert {
            abs_tol: 1e-2 * moved,
            rel_tol: 1e-2,
            ..Assert::default()
        }
        .eq_within_tols(&implicit[400], &explicit[400])?;
        assert!((&implicit[400] - &lumped[400]).norm().value() > 1e-3 * moved);
        Ok(())
    }
    #[test]
    fn nodes_moved_with_the_body_by_multipliers_leave_it_in_uniform_motion()
    -> Result<(), AssertionError> {
        use crate::{
            fem::boundary::{BoundaryConditions, ConstrainAt, Displacement},
            units::Length,
        };
        let (model, dt) = (model(), 1e-3);
        let by = Enforcement::Multipliers;
        let conditions = BoundaryConditions::<Solid<3>>::new()
            .prescribe_nodes_with_by(by, Displacement::<0>, 0..3, |time| {
                Length::meters(3.0 * time.value())
            })
            .prescribe_nodes_with_by(by, Displacement::<1>, 0..3, |time| {
                Length::meters(-time.value())
            })
            .prescribe_nodes_with_by(by, Displacement::<2>, 0..3, |time| {
                Length::meters(2.0 * time.value())
            });
        let (times, coordinates, velocities, accelerations) = ElasticImplicitDynamics::integrate(
            &model,
            Lumped,
            &integrator(dt),
            solver(),
            &time(dt),
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, -1.0, 2.0]),
            ),
            &(),
            &conditions,
        )?;
        let elapsed = times[times.len() - 1].in_seconds();
        let expected =
            COORDINATES.map(|[x, y, z]| [x + 3.0 * elapsed, y - 1.0 * elapsed, z + 2.0 * elapsed]);
        noise_tolerant().eq_within_tols(
            &coordinates[coordinates.len() - 1],
            &NodalCoordinates::from(expected),
        )?;
        noise_tolerant().eq_within_tols(
            &velocities[velocities.len() - 1],
            &uniform_velocities([3.0, -1.0, 2.0]),
        )?;
        noise_tolerant().eq_within_tols(
            &accelerations[accelerations.len() - 1],
            &NodalAccelerations::zero(COORDINATES.len()),
        )
    }
}

mod consistent_masses {
    use super::*;
    use crate::{
        fem::solid::mass::{InverseMass, MassMatrix},
        math::integrate::VelocityVerlet,
        units::Time,
    };
    const FIXED: [usize; 4] = [0, 1, 2, 5];
    #[test]
    fn the_consistent_masses_of_a_hexahedron_total_its_mass() -> Result<(), AssertionError> {
        use crate::fem::element::linear::Hexahedron;
        let reference = NodalReferenceCoordinates::from([
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [2.0, 0.0, 3.0],
            [2.0, 1.0, 3.0],
            [0.0, 1.0, 3.0],
        ]);
        let model: Model<Block<NeoHookean, Hexahedron, 8, 3, 8, 8, Quantity<Density>>, 3> = (
            Block::from((
                NeoHookean {
                    shear_modulus: Stress::pascals(3.0e9),
                    bulk_modulus: Stress::pascals(13.0e9),
                },
                DENSITY,
                vec![[0, 1, 2, 3, 4, 5, 6, 7]],
                &reference,
            )),
            reference,
        )
            .into();
        Assert::default().eq_within_tols(
            model
                .nodal_masses()
                .iter()
                .map(|row| row.entries().map(|(_, mass)| mass.value()).sum::<f64>())
                .sum::<f64>(),
            &(DENSITY.value() * 6.0),
        )
    }
    fn integrator() -> VelocityVerlet {
        VelocityVerlet::new(Time::seconds(1e-4))
    }
    fn forces() -> NodalForcesSolid<3> {
        NodalForcesSolid::from(vec![
            [1.0, -2.0, 3.0],
            [0.5, 0.1, -4.0],
            [4.0, 4.0, 4.0],
            [-1.0, 0.0, 2.0],
            [7.0, -3.0, 0.25],
        ])
    }
    #[test]
    fn fixed_degrees_of_freedom_are_eliminated_from_the_solve() -> Result<(), AssertionError> {
        let masses = model().nodal_masses();
        let inverse = MassMatrix::<3>::inverse(&masses, &FIXED)?;
        let accelerations = inverse.nodal_accelerations(&unbalanced(&forces()));
        FIXED
            .iter()
            .for_each(|&index| assert_eq!(accelerations[index / 3][index % 3].value(), 0.0));
        let mut residual = masses.inertial_forces(&accelerations) - &forces();
        FIXED
            .iter()
            .for_each(|&index| residual[index / 3][index % 3] = Default::default());
        Assert {
            abs_tol: 1e-9,
            rel_tol: 1e-9,
            ..Assert::default()
        }
        .zero_within_tols(&residual)
    }
    #[test]
    fn without_fixed_degrees_of_freedom_the_full_mass_is_solved() -> Result<(), AssertionError> {
        let masses = model().nodal_masses();
        let free =
            MassMatrix::<3>::inverse(&masses, &[])?.nodal_accelerations(&unbalanced(&forces()));
        let full = masses
            .factor::<3>()?
            .nodal_accelerations(&unbalanced(&forces()));
        Assert {
            abs_tol: 1e-9,
            rel_tol: 1e-9,
            ..Assert::default()
        }
        .eq_within_tols(&free, &full)
    }
    #[test]
    fn a_free_body_falls_with_gravity() -> Result<(), AssertionError> {
        let model = model();
        let weights = weights(&model, Consistent);
        let (times, coordinates, ..) = model.integrate(
            Execution::Serial,
            Unchecked,
            Consistent,
            &integrator(),
            &[Time::seconds(0.0), Time::seconds(0.01)],
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([0.0; 3]),
            ),
            &weights,
            &fixed_dofs(&[]),
        )?;
        let elapsed = times[times.len() - 1].in_seconds();
        let g = STANDARD_GRAVITY.in_meters_per_second_squared();
        noise_tolerant().eq_within_tols(
            &coordinates[coordinates.len() - 1],
            &NodalCoordinates::from(
                COORDINATES.map(|[x, y, z]| [x, y, z - 0.5 * g * elapsed * elapsed]),
            ),
        )
    }
    #[test]
    fn fixed_degrees_of_freedom_do_not_move() -> Result<(), AssertionError> {
        let model = model();
        let weights = weights(&model, Consistent);
        let (_, coordinates, velocities, accelerations) = model.integrate(
            Execution::Serial,
            Unchecked,
            Consistent,
            &integrator(),
            &[Time::seconds(0.0), Time::seconds(0.01)],
            (
                NodalCoordinates::from(COORDINATES),
                uniform_velocities([3.0, 0.0, 4.0]),
            ),
            &weights,
            &fixed_dofs(&FIXED),
        )?;
        let (last, initial) = (
            &coordinates[coordinates.len() - 1],
            NodalCoordinates::from(COORDINATES),
        );
        let end = velocities.len() - 1;
        FIXED.iter().for_each(|&index| {
            assert_eq!(last[index / 3][index % 3], initial[index / 3][index % 3]);
            assert_eq!(velocities[end][index / 3][index % 3].value(), 0.0);
            assert_eq!(accelerations[end][index / 3][index % 3].value(), 0.0);
        });
        assert_ne!(last[3], initial[3]);
        Ok(())
    }
    #[test]
    fn lumped_and_consistent_masses_give_the_same_fall() -> Result<(), AssertionError> {
        let model = model();
        macro_rules! fall {
            ($masses:expr) => {{
                let (_, coordinates, ..) = model.integrate(
                    Execution::Serial,
                    Unchecked,
                    $masses,
                    &integrator(),
                    &[Time::seconds(0.0), Time::seconds(0.01)],
                    (
                        NodalCoordinates::from(COORDINATES),
                        uniform_velocities([0.0; 3]),
                    ),
                    &weights(&model, $masses),
                    &fixed_dofs(&[]),
                )?;
                coordinates[coordinates.len() - 1].clone()
            }};
        }
        noise_tolerant().eq_within_tols(&fall!(Lumped), &fall!(Consistent))
    }
}

mod bar_wave {
    use super::*;
    use crate::{
        fem::{
            NodalAccelerationsHistory, NodalCoordinatesHistory, NodalVelocitiesHistory,
            element::linear::Hexahedron,
        },
        math::integrate::{
            DormandPrince, DormandPrinceFixedStep, ExplicitDynamics, VelocityVerlet,
        },
        units::Time,
    };
    type Bar = Block<NeoHookean, Hexahedron, 8, 3, 8, 8, Quantity<Density>>;
    const ELEMENTS: usize = 40;
    const LENGTH: f64 = 1.0;
    const WIDTH: f64 = 0.1;
    const SHEAR_MODULUS: f64 = 3.0e9;
    const BULK_MODULUS: f64 = 13.0e9;
    const STRAIN: f64 = 1.0e-4;
    fn constrained_modulus() -> f64 {
        BULK_MODULUS + 4.0 * SHEAR_MODULUS / 3.0
    }
    fn wave_speed() -> f64 {
        (constrained_modulus() / DENSITY.in_kilograms_per_cubic_meter()).sqrt()
    }
    fn layer(k: usize) -> [[f64; 3]; 4] {
        let z = LENGTH * k as f64 / ELEMENTS as f64;
        [
            [0.0, 0.0, z],
            [WIDTH, 0.0, z],
            [WIDTH, WIDTH, z],
            [0.0, WIDTH, z],
        ]
    }
    fn coordinates() -> Vec<[f64; 3]> {
        (0..=ELEMENTS).flat_map(layer).collect()
    }
    fn model() -> Model<Bar, 3> {
        let reference = NodalReferenceCoordinates::from(coordinates());
        (
            Bar::from((
                NeoHookean {
                    shear_modulus: Stress::pascals(SHEAR_MODULUS),
                    bulk_modulus: Stress::pascals(BULK_MODULUS),
                },
                DENSITY,
                (0..ELEMENTS)
                    .map(|k| core::array::from_fn(|i| 4 * k + i))
                    .collect::<Vec<[usize; 8]>>(),
                &reference,
            )),
            reference,
        )
            .into()
    }
    fn fixed() -> Vec<usize> {
        let nodes = 4 * (ELEMENTS + 1);
        (0..nodes)
            .flat_map(|node| [3 * node, 3 * node + 1])
            .chain((0..4).map(|node| 3 * node + 2))
            .collect()
    }
    fn tip_load() -> (NodalForcesSolid<3>, f64) {
        let force = STRAIN * constrained_modulus() * WIDTH * WIDTH;
        let mut forces = vec![[0.0; 3]; 4 * (ELEMENTS + 1)];
        (4 * ELEMENTS..4 * (ELEMENTS + 1)).for_each(|node| forces[node][2] = force / 4.0);
        (NodalForcesSolid::from(forces), STRAIN * LENGTH)
    }
    type History = (crate::math::integrate::Times, Vec<f64>);
    type Failure = crate::math::integrate::IntegrationError;
    fn run_with(
        integrator: &impl ExplicitDynamics<
            NodalCoordinates<3>,
            NodalCoordinatesHistory<3>,
            NodalVelocitiesHistory<3>,
            NodalAccelerationsHistory<3>,
        >,
        time: &[Quantity<Time>],
    ) -> Result<History, Failure> {
        let model = model();
        let (forces, _) = tip_load();
        let loads = crate::domain::boundary::Loads::<crate::domain::boundary::Solid<3>>::new()
            .nodal_forces(
                &crate::domain::NodalReferenceCoordinates::from(self::coordinates()),
                forces,
            )
            .unwrap();
        let (times, coordinates, ..) = model.integrate(
            Execution::Serial,
            Unchecked,
            Lumped,
            integrator,
            time,
            (
                NodalCoordinates::from(self::coordinates()),
                NodalVelocities::from(vec![[0.0; 3]; 4 * (ELEMENTS + 1)]),
            ),
            &loads,
            &fixed_dofs(&fixed()),
        )?;
        let tip = 4 * ELEMENTS;
        let displacements = coordinates
            .iter()
            .map(|coordinates| coordinates[tip][2].value() - LENGTH)
            .collect();
        Ok((times, displacements))
    }
    fn run(dt: f64, end: f64) -> Result<History, Failure> {
        run_with(
            &VelocityVerlet::new(Time::seconds(dt)),
            &[Time::seconds(0.0), Time::seconds(end)],
        )
    }
    fn grid(dt: f64, end: f64) -> Vec<Quantity<Time>> {
        let steps = (end / dt).ceil() as usize;
        (0..=steps)
            .map(|step| Time::seconds(end * step as f64 / steps as f64))
            .collect()
    }
    fn peak((times, displacements): &History) -> (f64, f64) {
        let (step, displacement) =
            displacements
                .iter()
                .copied()
                .enumerate()
                .fold(
                    (0, f64::MIN),
                    |best, (step, u)| if u > best.1 { (step, u) } else { best },
                );
        (times[step].value(), displacement)
    }
    fn assert_wave_peak(history: &History) {
        let transit = 2.0 * LENGTH / wave_speed();
        let static_deflection = tip_load().1;
        let (time, displacement) = peak(history);
        assert!(
            (time / transit - 1.0).abs() < 0.03,
            "peak at {time} of {transit}"
        );
        assert!(
            (displacement / (2.0 * static_deflection) - 1.0).abs() < 0.05,
            "peak {displacement} of {}",
            2.0 * static_deflection
        );
    }
    fn element_transit_time() -> f64 {
        LENGTH / ELEMENTS as f64 / wave_speed()
    }
    #[test]
    fn the_tip_of_a_loaded_bar_peaks_after_two_wave_transits_at_twice_the_static_deflection() {
        let transit = 2.0 * LENGTH / wave_speed();
        let (times, displacements) = run(0.5 * element_transit_time(), 1.5 * transit).unwrap();
        let (peak, displacement) =
            displacements
                .iter()
                .copied()
                .enumerate()
                .fold(
                    (0, f64::MIN),
                    |best, (step, u)| if u > best.1 { (step, u) } else { best },
                );
        let static_deflection = tip_load().1;
        assert!(
            (times[peak].value() / transit - 1.0).abs() < 0.03,
            "peak at {} of {transit}",
            times[peak].value()
        );
        assert!(
            (displacement / (2.0 * static_deflection) - 1.0).abs() < 0.05,
            "peak {displacement} of {}",
            2.0 * static_deflection
        );
    }
    #[test]
    fn the_tip_of_a_loaded_bar_moves_at_the_strain_times_the_wave_speed_until_the_wave_returns() {
        let transit = 2.0 * LENGTH / wave_speed();
        let (times, displacements) = run(0.5 * element_transit_time(), 0.5 * transit).unwrap();
        let end = displacements.len() - 1;
        let expected = STRAIN * wave_speed() * times[end].value();
        assert!(
            (displacements[end] / expected - 1.0).abs() < 0.02,
            "{} of {expected}",
            displacements[end]
        );
    }
    #[test]
    fn a_stacked_fixed_step_integrator_reproduces_the_wave_peak() {
        let transit = 2.0 * LENGTH / wave_speed();
        let history = run_with(
            &DormandPrinceFixedStep::default(),
            &grid(0.5 * element_transit_time(), 1.5 * transit),
        )
        .unwrap();
        assert_wave_peak(&history);
    }
    #[test]
    fn a_stacked_adaptive_integrator_reproduces_the_wave_peak() {
        let transit = 2.0 * LENGTH / wave_speed();
        let history = run_with(
            &DormandPrince::default(),
            &[Time::seconds(0.0), Time::seconds(1.5 * transit)],
        )
        .unwrap();
        assert_wave_peak(&history);
    }
    #[test]
    fn stacked_and_velocity_verlet_agree_on_the_same_grid() {
        let transit = 2.0 * LENGTH / wave_speed();
        let time = grid(0.5 * element_transit_time(), 1.5 * transit);
        let stacked = run_with(&DormandPrinceFixedStep::default(), &time).unwrap();
        let verlet = run_with(&VelocityVerlet::new(Time::seconds(0.0)), &time).unwrap();
        assert_eq!(stacked.1.len(), verlet.1.len());
        let scale = 2.0 * tip_load().1;
        stacked
            .1
            .iter()
            .zip(verlet.1.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < 0.05 * scale, "{a} against {b}"));
    }
    #[test]
    fn a_time_step_above_the_transit_time_of_an_element_diverges() {
        let transit = 2.0 * LENGTH / wave_speed();
        let stable = run(0.9 * element_transit_time(), 1.5 * transit).unwrap().1;
        let unstable = run(1.5 * element_transit_time(), 1.5 * transit);
        let static_deflection = tip_load().1;
        assert!(stable.iter().all(|u| u.abs() < 3.0 * static_deflection));
        assert!(match unstable {
            Err(_) => true,
            Ok((_, displacements)) => displacements
                .iter()
                .any(|u| !u.is_finite() || u.abs() > 1.0e3 * static_deflection),
        });
    }
}

mod plane_strain {
    use crate::{
        constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
        domain::{
            solid::{elastic::ElasticElements as _, time_scale::TimeScaleElements as _},
            time_scale::{largest_eigenvalue, time_scale_from_eigenvalue},
        },
        fem::{
            Model, NodalCoordinates, NodalReferenceCoordinates, NodalVelocities,
            block::Block,
            boundary::{Enforcement, Loads, Rows, Solid},
            element::planar::{Quadrilateral, Triangle},
            solid::{
                Checked, ElasticExplicitDynamics, Execution, Lumped,
                hyperelastic::HyperelasticElements as _,
            },
        },
        math::{
            Current, Quantity, Tensor, TensorRank1,
            assert::{Assert, AssertionError},
            integrate::{IntegrationError, VelocityVerlet},
        },
        units::{
            Acceleration, Density, Energy, ForcePerLength, Length, Mass, STANDARD_GRAVITY, Stress,
            Time,
        },
    };

    const SIDE: usize = 6;
    const NODES: usize = SIDE * SIDE;
    const SPACING: f64 = 0.1;
    const THICKNESS: f64 = 0.5;
    const DENSITY: Quantity<Density> = Density::kilograms_per_cubic_meter(1000.0);
    const DT: f64 = 1e-2;
    const STEPS: usize = 100;
    const CHECKED: Checked = Checked {
        safety: 0.5,
        interval: 100,
    };

    fn material() -> PlaneStrain<NeoHookean> {
        PlaneStrain(NeoHookean {
            bulk_modulus: Stress::pascals(13.0),
            shear_modulus: Stress::pascals(3.0),
        })
    }

    fn reference() -> NodalReferenceCoordinates<2> {
        (0..NODES)
            .map(|index| {
                [
                    (index % SIDE) as f64 * SPACING,
                    (index / SIDE) as f64 * SPACING,
                ]
                .into()
            })
            .collect()
    }

    fn cells() -> impl Iterator<Item = usize> {
        (0..SIDE - 1).flat_map(|j| (0..SIDE - 1).map(move |i| i + SIDE * j))
    }

    fn triangles() -> Vec<[usize; 3]> {
        cells()
            .flat_map(|a| [[a, a + 1, a + SIDE + 1], [a, a + SIDE + 1, a + SIDE]])
            .collect()
    }

    fn quadrilaterals() -> Vec<[usize; 4]> {
        cells()
            .map(|a| [a, a + 1, a + SIDE + 1, a + SIDE])
            .collect()
    }

    fn start() -> NodalCoordinates<2> {
        reference()
            .iter()
            .map(|x| TensorRank1::<2, Current, Length>::from([x[0].value(), x[1].value()]))
            .collect::<Vec<_>>()
            .into()
    }

    fn at_rest() -> NodalVelocities<2> {
        vec![[0.0; 2]; NODES].into()
    }

    fn released() -> NodalCoordinates<2> {
        let mut coordinates = start();
        coordinates[NODES / 2 + SIDE / 2] += TensorRank1::<2, Current, Length>::from([1e-3, 0.0]);
        coordinates
    }

    fn free() -> Rows<Solid<2>> {
        Rows::new(Enforcement::Elimination)
    }

    fn integrator(step: f64) -> VelocityVerlet {
        VelocityVerlet::new(Time::seconds(step))
    }

    fn time(steps: usize) -> [Quantity<Time>; 2] {
        [Time::seconds(0.0), Time::seconds(steps as f64 * DT)]
    }

    fn noise_tolerant() -> Assert {
        Assert {
            abs_tol: 1e-6,
            rel_tol: 1e-6,
            ..Assert::default()
        }
    }

    fn slab_mass() -> f64 {
        let side = (SIDE - 1) as f64 * SPACING;
        DENSITY.value() * side * side * THICKNESS
    }

    macro_rules! plane_strain {
        ($name:ident, $element:ty, $g:literal, $n:literal, $connectivity:expr) => {
            mod $name {
                use super::*;

                type B = Block<PlaneStrain<NeoHookean>, $element, $g, 2, $n, $n, Quantity<Density>>;

                fn block() -> B {
                    Block::from((
                        material(),
                        $connectivity,
                        &reference(),
                        Quantity::<Length>::new(THICKNESS),
                    ))
                    .with_density(DENSITY)
                }

                fn model() -> Model<B, 2> {
                    (block(), reference()).into()
                }

                #[test]
                fn the_mass_is_the_density_times_the_area_times_the_thickness()
                -> Result<(), AssertionError> {
                    Assert::default().eq_within_tols(block().mass().value(), &slab_mass())?;
                    Assert::default().eq_within_tols(
                        model()
                            .nodal_lumped_masses()
                            .iter()
                            .map(|mass| mass.value())
                            .sum::<f64>(),
                        &slab_mass(),
                    )
                }

                #[test]
                fn the_lumped_masses_are_positive() {
                    assert!(
                        model()
                            .nodal_lumped_masses()
                            .iter()
                            .all(|mass| mass.value() > 0.0)
                    )
                }

                #[test]
                fn a_free_plane_falls_with_gravity() -> Result<(), AssertionError> {
                    let model = model();
                    let g = STANDARD_GRAVITY.in_meters_per_second_squared();
                    let acceleration: TensorRank1<2, Current, Acceleration> = [0.0, -g].into();
                    let weights = Loads::<Solid<2>>::new()
                        .body_acceleration(&model, Lumped, &acceleration)
                        .unwrap();
                    let (times, coordinates, velocities, _) = model.integrate(
                        Execution::Serial,
                        CHECKED,
                        Lumped,
                        &integrator(DT),
                        &time(STEPS),
                        (start(), at_rest()),
                        &weights,
                        &free(),
                    )?;
                    let elapsed = times[times.len() - 1].in_seconds();
                    let fallen: NodalCoordinates<2> = reference()
                        .iter()
                        .map(|x| {
                            TensorRank1::<2, Current, Length>::from([
                                x[0].value(),
                                x[1].value() - 0.5 * g * elapsed * elapsed,
                            ])
                        })
                        .collect::<Vec<_>>()
                        .into();
                    noise_tolerant().eq_within_tols(&coordinates[STEPS], &fallen)?;
                    let speed: NodalVelocities<2> = vec![[0.0, -g * elapsed]; NODES].into();
                    noise_tolerant().eq_within_tols(&velocities[STEPS], &speed)
                }

                #[test]
                fn the_total_energy_of_a_released_node_is_conserved() -> Result<(), AssertionError>
                {
                    let model = model();
                    let masses = model.nodal_lumped_masses();
                    let steps = 200;
                    let (_, coordinates, velocities, _) = model.integrate(
                        Execution::Serial,
                        CHECKED,
                        Lumped,
                        &integrator(DT),
                        &time(steps),
                        (released(), at_rest()),
                        &(),
                        &free(),
                    )?;
                    let energy = |step: usize| -> Quantity<Energy> {
                        masses.kinetic_energy(&velocities[step])
                            + model.helmholtz_free_energy(&coordinates[step]).unwrap()
                    };
                    let initial = energy(0);
                    assert!(initial.in_joules() > 0.0);
                    assert!(velocities[steps].iter().any(|v| v.norm().value() > 0.0));
                    (0..=steps).try_for_each(|step| {
                        Assert {
                            abs_tol: 0.0,
                            rel_tol: 1e-3,
                            ..Assert::default()
                        }
                        .eq_within_tols(energy(step), &initial)
                    })
                }

                #[test]
                fn the_momentum_of_a_released_node_stays_zero() -> Result<(), AssertionError> {
                    let model = model();
                    let masses = model.nodal_lumped_masses();
                    let steps = 200;
                    let (_, _, velocities, _) = model.integrate(
                        Execution::Serial,
                        CHECKED,
                        Lumped,
                        &integrator(DT),
                        &time(steps),
                        (released(), at_rest()),
                        &(),
                        &free(),
                    )?;
                    let momentum = |step: usize| -> [f64; 2] {
                        masses.iter().zip(velocities[step].iter()).fold(
                            [0.0; 2],
                            |sum, (mass, velocity)| {
                                [
                                    sum[0] + mass.value() * velocity[0].value(),
                                    sum[1] + mass.value() * velocity[1].value(),
                                ]
                            },
                        )
                    };
                    let scale = velocities[steps].iter().zip(masses.iter()).fold(
                        0.0_f64,
                        |most, (velocity, mass)| {
                            most.max((mass.value() * velocity.norm().value()).abs())
                        },
                    );
                    assert!(scale > 0.0);
                    (0..=steps).try_for_each(|step| {
                        let total = momentum(step);
                        assert!(
                            total[0].abs().max(total[1].abs()) <= 1e-9 * scale,
                            "step {step}: the momentum is {total:?}, of a scale {scale}"
                        );
                        Ok(())
                    })
                }

                #[test]
                fn a_step_too_large_for_the_plane_is_rejected() {
                    let result = model().integrate(
                        Execution::Serial,
                        Checked {
                            safety: 0.5,
                            interval: 1,
                        },
                        Lumped,
                        &integrator(10.0),
                        &[Time::seconds(0.0), Time::seconds(100.0)],
                        (released(), at_rest()),
                        &(),
                        &free(),
                    );
                    match result {
                        Err(IntegrationError::UnstableTimeStep(step, limit, _)) => {
                            assert_eq!(step, 10.0);
                            assert!(limit.is_finite() && limit > 0.0 && limit < step)
                        }
                        other => panic!("{:?}", other.map(|_| ())),
                    }
                }

                #[test]
                fn a_checked_step_inside_the_bound_is_accepted() {
                    let result = model().integrate(
                        Execution::Serial,
                        Checked {
                            safety: 0.5,
                            interval: 1,
                        },
                        Lumped,
                        &integrator(DT),
                        &time(20),
                        (released(), at_rest()),
                        &(),
                        &free(),
                    );
                    assert!(result.is_ok())
                }

                #[test]
                fn the_bound_is_not_longer_than_the_time_scale_of_the_assembled_system() {
                    let model = model();
                    let coordinates = released();
                    let masses: Vec<Quantity<Mass>> = model
                        .nodal_lumped_masses()
                        .iter()
                        .flat_map(|&mass| [mass; 2])
                        .collect();
                    let mut dense = vec![
                        vec![Quantity::<ForcePerLength>::default(); masses.len()];
                        masses.len()
                    ];
                    model
                        .nodal_stiffnesses(&coordinates)
                        .unwrap()
                        .iter()
                        .enumerate()
                        .for_each(|(a, row)| {
                            row.entries().for_each(|(b, block)| {
                                (0..2).for_each(|i| {
                                    (0..2).for_each(|j| dense[2 * a + i][2 * b + j] = block[i][j])
                                })
                            })
                        });
                    let exact = time_scale_from_eigenvalue(largest_eigenvalue(
                        masses.len(),
                        |row, column| dense[row][column],
                        &masses,
                    ))
                    .in_seconds();
                    let bound = model
                        .fastest_time_scale(&reference(), &coordinates)
                        .unwrap()
                        .in_seconds();
                    assert!(bound.is_finite() && bound > 0.0);
                    assert!(bound <= exact * (1.0 + 1e-8), "{bound} > {exact}");
                }
            }
        };
    }

    plane_strain!(triangles, Triangle, 1, 3, triangles());
    plane_strain!(quadrilaterals, Quadrilateral, 4, 4, quadrilaterals());

    mod consistent_quadrilaterals {
        use super::*;
        use crate::fem::solid::{Consistent, Unchecked};

        type B = Block<PlaneStrain<NeoHookean>, Quadrilateral, 4, 2, 4, 4, Quantity<Density>>;

        fn model() -> Model<B, 2> {
            (
                Block::from((
                    material(),
                    quadrilaterals(),
                    &reference(),
                    Quantity::<Length>::new(THICKNESS),
                ))
                .with_density(DENSITY),
                reference(),
            )
                .into()
        }

        #[test]
        fn the_consistent_masses_total_the_mass_of_the_slab() -> Result<(), AssertionError> {
            let masses = model().nodal_masses();
            Assert::default().eq_within_tols(
                masses
                    .iter()
                    .map(|row| row.entries().map(|(_, mass)| mass.value()).sum::<f64>())
                    .sum::<f64>(),
                &slab_mass(),
            )
        }

        #[test]
        fn a_free_plane_falls_with_gravity_with_consistent_masses() -> Result<(), AssertionError> {
            let model = model();
            let g = STANDARD_GRAVITY.in_meters_per_second_squared();
            let acceleration: TensorRank1<2, Current, Acceleration> = [0.0, -g].into();
            let weights = Loads::<Solid<2>>::new()
                .body_acceleration(&model, Consistent, &acceleration)
                .unwrap();
            let (times, coordinates, velocities, _) = model.integrate(
                Execution::Serial,
                Unchecked,
                Consistent,
                &integrator(DT),
                &time(STEPS),
                (start(), at_rest()),
                &weights,
                &free(),
            )?;
            let elapsed = times[times.len() - 1].in_seconds();
            let fallen: NodalCoordinates<2> = reference()
                .iter()
                .map(|x| {
                    TensorRank1::<2, Current, Length>::from([
                        x[0].value(),
                        x[1].value() - 0.5 * g * elapsed * elapsed,
                    ])
                })
                .collect::<Vec<_>>()
                .into();
            noise_tolerant().eq_within_tols(&coordinates[STEPS], &fallen)?;
            let speed: NodalVelocities<2> = vec![[0.0, -g * elapsed]; NODES].into();
            noise_tolerant().eq_within_tols(&velocities[STEPS], &speed)
        }

        #[test]
        fn the_total_energy_of_a_released_node_is_conserved_with_consistent_masses()
        -> Result<(), AssertionError> {
            let model = model();
            let masses = model.nodal_masses();
            let steps = 200;
            let (_, coordinates, velocities, _) = model.integrate(
                Execution::Serial,
                Unchecked,
                Consistent,
                &integrator(DT),
                &time(steps),
                (released(), at_rest()),
                &(),
                &free(),
            )?;
            let energy = |step: usize| -> Quantity<Energy> {
                masses.kinetic_energy(&velocities[step])
                    + model.helmholtz_free_energy(&coordinates[step]).unwrap()
            };
            let initial = energy(0);
            assert!(initial.in_joules() > 0.0);
            assert!(velocities[steps].iter().any(|v| v.norm().value() > 0.0));
            (0..=steps).try_for_each(|step| {
                Assert {
                    abs_tol: 0.0,
                    rel_tol: 1e-3,
                    ..Assert::default()
                }
                .eq_within_tols(energy(step), &initial)
            })
        }

        #[test]
        fn the_consistent_motion_differs_from_the_lumped_motion() -> Result<(), AssertionError> {
            let model = model();
            let run = |consistent: bool| {
                if consistent {
                    model.integrate(
                        Execution::Serial,
                        Unchecked,
                        Consistent,
                        &integrator(DT),
                        &time(STEPS),
                        (released(), at_rest()),
                        &(),
                        &free(),
                    )
                } else {
                    model.integrate(
                        Execution::Serial,
                        Unchecked,
                        Lumped,
                        &integrator(DT),
                        &time(STEPS),
                        (released(), at_rest()),
                        &(),
                        &free(),
                    )
                }
            };
            let (_, consistent, ..) = run(true)?;
            let (_, lumped, ..) = run(false)?;
            let moved = (&consistent[STEPS] - &start()).norm().value();
            assert!(moved > 0.0);
            assert!((&consistent[STEPS] - &lumped[STEPS]).norm().value() > 1e-3 * moved);
            Ok(())
        }
    }
}
