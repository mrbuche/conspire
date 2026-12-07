use crate::domain::nodal::block::Block;
use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{
        boundary::{Loads, Solid},
        solid::{dynamics::test::fixed_dofs, loads::DeadLoad},
        sph::test::{apply, material, reference, support, volumes},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
        integrate::VelocityVerlet,
    },
    mechanics::Displacement,
    sph::{
        Checked, ElasticElements, ElasticExplicitDynamics, Execution, HyperelasticElements, Lumped,
        MassChoice, Model, NodalAccelerations, NodalCoordinates, NodalVelocities,
    },
    units::{Density, Energy, STANDARD_GRAVITY, Time},
};

const SIDE: usize = 4;
const PARTICLES: usize = SIDE * SIDE * SIDE;
const DENSITY: Quantity<Density> = Density::kilograms_per_cubic_meter(1000.0);
const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const DT: f64 = 1e-2;
const STEPS: usize = 100;
const CHECKED: Checked = Checked {
    safety: 0.5,
    interval: 100,
};

type B = Block<NeoHookean, Quantity<Density>>;

fn model() -> Model<B, 3> {
    let reference = reference(SIDE);
    (
        B::try_from((material(), DENSITY, &reference, volumes(SIDE), support())).unwrap(),
        reference,
    )
        .into()
}

fn start() -> NodalCoordinates<3> {
    apply(IDENTITY, &reference(SIDE))
}

fn uniform_velocities(velocity: [f64; 3]) -> NodalVelocities<3> {
    vec![velocity; PARTICLES].into()
}

fn gravity() -> NodalAccelerations<3> {
    vec![[0.0, 0.0, -STANDARD_GRAVITY.in_meters_per_second_squared()]; PARTICLES].into()
}

fn weights<T, C>(model: &Model<T, 3>, mass: C) -> Loads<Solid<3>, ((), DeadLoad)>
where
    C: MassChoice<Model<T, 3>, 3>,
{
    Loads::<Solid<3>>::new()
        .body_acceleration(model, mass, &gravity()[0])
        .unwrap()
}

fn noise_tolerant() -> Assert {
    Assert {
        abs_tol: 1e-6,
        rel_tol: 1e-6,
        ..Assert::default()
    }
}

fn integrator() -> VelocityVerlet {
    VelocityVerlet::new(Time::seconds(DT))
}

fn time(steps: usize) -> [Quantity<Time>; 2] {
    [Time::seconds(0.0), Time::seconds(steps as f64 * DT)]
}

fn shifted(shift: [f64; 3]) -> NodalCoordinates<3> {
    reference(SIDE)
        .iter()
        .map(|x| {
            [
                x[0].value() + shift[0],
                x[1].value() + shift[1],
                x[2].value() + shift[2],
            ]
        })
        .collect::<Vec<_>>()
        .into()
}

fn released() -> NodalCoordinates<3> {
    let mut coordinates = start();
    coordinates[PARTICLES / 2] += Displacement::from([1e-3, 0.0, 0.0]);
    coordinates
}

#[test]
fn a_body_in_its_reference_configuration_falls_with_gravity() -> Result<(), AssertionError> {
    let model = model();
    let masses = model.nodal_lumped_masses();
    let weights = weights(&model, Lumped);
    let accelerations =
        model.nodal_accelerations(&start(), Time::seconds(0.0), &weights, &masses)?;
    noise_tolerant().eq_within_tols(&accelerations, &gravity())
}

#[test]
fn internal_forces_decelerate_what_they_resist() -> Result<(), AssertionError> {
    let model = model();
    let masses = model.nodal_lumped_masses();
    let released = released();
    let internal = model.nodal_forces(&released)?;
    let accelerations = model.nodal_accelerations(&released, Time::seconds(0.0), &(), &masses)?;
    let balance = masses.inertial_forces(&accelerations) + &internal;
    noise_tolerant().zero_within_tols(&balance)
}

#[test]
fn a_free_body_in_uniform_motion_translates_uniformly() -> Result<(), AssertionError> {
    let model = model();
    let (times, coordinates, ..) = model.integrate(
        Execution::Serial,
        CHECKED,
        Lumped,
        &integrator(),
        &time(STEPS),
        (start(), uniform_velocities([0.3, -0.1, 0.2])),
        &(),
        &fixed_dofs(&[]),
    )?;
    let elapsed = times[times.len() - 1].in_seconds();
    noise_tolerant().eq_within_tols(
        &coordinates[coordinates.len() - 1],
        &shifted([0.3 * elapsed, -0.1 * elapsed, 0.2 * elapsed]),
    )
}

#[test]
fn a_free_body_falls_with_gravity() -> Result<(), AssertionError> {
    let model = model();
    let weights = weights(&model, Lumped);
    let (times, coordinates, velocities, accelerations) = model.integrate(
        Execution::Serial,
        CHECKED,
        Lumped,
        &integrator(),
        &time(STEPS),
        (start(), uniform_velocities([0.0; 3])),
        &weights,
        &fixed_dofs(&[]),
    )?;
    let (elapsed, g) = (
        times[times.len() - 1].in_seconds(),
        STANDARD_GRAVITY.in_meters_per_second_squared(),
    );
    noise_tolerant().eq_within_tols(
        &coordinates[STEPS],
        &shifted([0.0, 0.0, -0.5 * g * elapsed * elapsed]),
    )?;
    noise_tolerant().eq_within_tols(
        &velocities[STEPS],
        &uniform_velocities([0.0, 0.0, -g * elapsed]),
    )?;
    noise_tolerant().eq_within_tols(&accelerations[STEPS], &gravity())
}

#[test]
fn fixed_degrees_of_freedom_do_not_move() -> Result<(), AssertionError> {
    let model = model();
    let (_, coordinates, velocities, accelerations) = model.integrate(
        Execution::Serial,
        CHECKED,
        Lumped,
        &integrator(),
        &time(STEPS),
        (start(), uniform_velocities([0.003, 0.0, 0.004])),
        &(),
        &fixed_dofs(&[0, 1, 2, 5]),
    )?;
    let last = &coordinates[STEPS];
    assert_eq!(last[0], start()[0]);
    assert_eq!(last[1][2], start()[1][2]);
    assert_eq!(velocities[STEPS][0], [0.0; 3].into());
    assert_eq!(accelerations[STEPS][0], [0.0; 3].into());
    assert_ne!(last[3], start()[3]);
    Ok(())
}

#[test]
fn the_total_energy_of_a_released_particle_is_conserved() -> Result<(), AssertionError> {
    let model = model();
    let masses = model.nodal_lumped_masses();
    let steps = 200;
    let (_, coordinates, velocities, _) = model.integrate(
        Execution::Serial,
        CHECKED,
        Lumped,
        &integrator(),
        &time(steps),
        (released(), uniform_velocities([0.0; 3])),
        &(),
        &fixed_dofs(&[]),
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
fn the_momentum_of_a_released_particle_stays_zero() -> Result<(), AssertionError> {
    let model = model();
    let masses = model.nodal_lumped_masses();
    let steps = 200;
    let (_, _, velocities, _) = model.integrate(
        Execution::Serial,
        CHECKED,
        Lumped,
        &integrator(),
        &time(steps),
        (released(), uniform_velocities([0.0; 3])),
        &(),
        &fixed_dofs(&[]),
    )?;
    let momentum = |step: usize| -> Vec<[f64; 3]> {
        masses
            .iter()
            .zip(velocities[step].iter())
            .map(|(mass, velocity)| [0, 1, 2].map(|axis| mass.value() * velocity[axis].value()))
            .collect()
    };
    let scale = (0..=steps)
        .flat_map(momentum)
        .flatten()
        .fold(0.0_f64, |most, p| most.max(p.abs()));
    assert!(scale > 0.0);
    (0..=steps).try_for_each(|step| {
        let total = momentum(step).iter().fold([0.0; 3], |sum, p| {
            [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]]
        });
        let largest = total.iter().fold(0.0_f64, |most, p| most.max(p.abs()));
        assert!(
            largest <= 1e-9 * scale,
            "step {step}: the momentum is {total:?}, of a scale {scale}"
        );
        Ok(())
    })
}

mod plane_strain {
    use super::{CHECKED, DENSITY, DT, noise_tolerant};
    use crate::{
        constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
        domain::{
            boundary::{Enforcement, Loads, Rows, Solid},
            nodal::block::Block,
            solid::{elastic::ElasticElements as _, time_scale::TimeScaleElements},
            sph::test::material,
            time_scale::{largest_eigenvalue, time_scale_from_eigenvalue},
        },
        math::{
            Current, Quantity, Tensor, TensorRank1,
            assert::{Assert, AssertionError},
            integrate::{IntegrationError, VelocityVerlet},
        },
        mechanics::ReferenceCoordinate,
        sph::{
            Checked, ElasticExplicitDynamics, Execution, HyperelasticElements, Lumped, Model,
            NodalCoordinates, NodalReferenceCoordinates, NodalVelocities,
        },
        units::{
            Acceleration, Area, Density, Energy, ForcePerLength, Length, Mass, STANDARD_GRAVITY,
            Time,
        },
    };

    const SIDE: usize = 6;
    const PARTICLES: usize = SIDE * SIDE;
    const SPACING: f64 = 0.1;
    const THICKNESS: f64 = 0.5;
    const STEPS: usize = 100;

    type B = Block<PlaneStrain<NeoHookean>, Quantity<Density>, 2>;

    fn reference() -> NodalReferenceCoordinates<2> {
        (0..PARTICLES)
            .map(|index| {
                ReferenceCoordinate::<2>::from([
                    (index % SIDE) as f64 * SPACING,
                    (index / SIDE) as f64 * SPACING,
                ])
            })
            .collect()
    }

    fn model() -> Model<B, 2> {
        let reference = reference();
        (
            B::try_from((
                PlaneStrain(material()),
                DENSITY,
                &reference,
                (
                    vec![Quantity::<Area>::new(SPACING * SPACING); PARTICLES],
                    Quantity::<Length>::new(THICKNESS),
                ),
                Quantity::new(2.5 * SPACING),
            ))
            .unwrap(),
            reference,
        )
            .into()
    }

    fn start() -> NodalCoordinates<2> {
        reference()
            .iter()
            .map(|x| TensorRank1::<2, Current, Length>::from([x[0].value(), x[1].value()]))
            .collect::<Vec<_>>()
            .into()
    }

    fn at_rest() -> NodalVelocities<2> {
        vec![[0.0; 2]; PARTICLES].into()
    }

    fn released() -> NodalCoordinates<2> {
        let mut coordinates = start();
        coordinates[PARTICLES / 2 + SIDE / 2] +=
            TensorRank1::<2, Current, Length>::from([1e-3, 0.0]);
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
        let speed: NodalVelocities<2> = vec![[0.0, -g * elapsed]; PARTICLES].into();
        noise_tolerant().eq_within_tols(&velocities[STEPS], &speed)
    }

    #[test]
    fn the_total_energy_of_a_released_particle_in_a_plane_is_conserved()
    -> Result<(), AssertionError> {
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
    fn the_momentum_of_a_released_particle_in_a_plane_stays_zero() -> Result<(), AssertionError> {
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
            masses
                .iter()
                .zip(velocities[step].iter())
                .fold([0.0; 2], |sum, (mass, velocity)| {
                    [
                        sum[0] + mass.value() * velocity[0].value(),
                        sum[1] + mass.value() * velocity[1].value(),
                    ]
                })
        };
        let scale = velocities[steps]
            .iter()
            .zip(masses.iter())
            .fold(0.0_f64, |most, (velocity, mass)| {
                most.max((mass.value() * velocity.norm().value()).abs())
            });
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
        let crossing = SPACING / ((13.0 + 4.0 / 3.0 * 3.0) / 1000.0_f64).sqrt();
        match result {
            Err(IntegrationError::UnstableTimeStep(step, limit, _)) => {
                assert_eq!(step, 10.0);
                assert!(
                    (0.1 * crossing..=crossing).contains(&limit),
                    "the limit is {limit}, and the crossing time is {crossing}"
                )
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

    type Dense = Vec<Vec<Quantity<ForcePerLength>>>;

    fn dense() -> (Dense, Vec<Quantity<Mass>>, NodalCoordinates<2>) {
        let model = model();
        let coordinates = released();
        let masses: Vec<Quantity<Mass>> = model
            .nodal_lumped_masses()
            .iter()
            .flat_map(|&mass| [mass; 2])
            .collect();
        let mut dense =
            vec![vec![Quantity::<ForcePerLength>::default(); masses.len()]; masses.len()];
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
        (dense, masses, coordinates)
    }

    #[test]
    fn the_bound_of_a_plane_is_the_largest_row_sum_over_the_mass() -> Result<(), AssertionError> {
        let (dense, masses, coordinates) = dense();
        let rate_squared = dense
            .iter()
            .zip(&masses)
            .map(|(row, mass)| {
                row.iter().map(|entry| entry.value().abs()).sum::<f64>() / mass.value()
            })
            .fold(0.0, f64::max);
        Assert {
            abs_tol: 0.0,
            rel_tol: 1e-12,
            ..Assert::default()
        }
        .eq_within_tols(
            model()
                .fastest_time_scale(&reference(), &coordinates)
                .unwrap()
                .in_seconds(),
            &(1.0 / rate_squared.sqrt()),
        )
    }

    #[test]
    fn the_bound_of_a_plane_is_not_longer_than_the_time_scale_of_the_assembled_system() {
        let (dense, masses, coordinates) = dense();
        let exact = time_scale_from_eigenvalue(largest_eigenvalue(
            masses.len(),
            |row, column| dense[row][column],
            &masses,
        ))
        .in_seconds();
        let bound = model()
            .fastest_time_scale(&reference(), &coordinates)
            .unwrap()
            .in_seconds();
        assert!(bound.is_finite() && bound > 0.0);
        assert!(bound <= exact * (1.0 + 1e-8), "{bound} > {exact}");
    }
}
