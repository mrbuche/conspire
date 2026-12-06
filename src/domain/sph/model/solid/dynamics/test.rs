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
