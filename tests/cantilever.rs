#![cfg(feature = "fem")]

//! A cantilever that bends under its own weight, from rest and straight, to compare with other
//! codes. Everything is in inches, pounds of force and seconds, which are consistent, so the
//! numbers are given to the library as they are.
//!
//! The beam is 555 by 30 by 30, of Neo-Hookean material with a Young's modulus of 30e6, a
//! Poisson's ratio of 0.3 and a density of 7.324e-4, under an acceleration of 32e5 in -y, to a
//! time of 2e-3. All of the displacements are fixed on the face at x = 0. The elements are the
//! stabilized (uniform gradient) hexahedra, 75 across the section by default, which is
//! 7,807,500 of them.
//!
//! The time step is 0.85 of the limit that the Courant-Friedrichs-Lewy estimate gives the
//! straight beam, and is checked against that estimate as the run goes. The limit falls as the
//! beam bends at the corners of the fixed face, by about a tenth by the final time, so a step
//! of nine tenths of it is refused late in the run. Nothing is read or written during the steps
//! that are timed.
//!
//! On a device:
//! `cargo test --release -F "gpu fem" --test cantilever on_a_device -- --ignored --nocapture`
//!
//! On the host:
//! `cargo test --release -F fem --test cantilever on_the_host -- --ignored --nocapture`
//!
//! The environment sets what is run: `CELLS` is the elements across the section, 75 by default;
//! `SCALE` is the fraction of the limit of the straight beam that the time step is; `INTERVAL` is
//! the steps from one check of the time step to the next, 1 by default; and `STEPS` takes only
//! that many of the steps, for timing alone. `THREADS` is the threads, which on the host are 4 by
//! default, and on a device, where they are only of the first estimate of the time step, are as
//! many as are available. On the host, `CHUNK` is the steps of each call of the integrator, which
//! keeps the state of every step that it takes, 10 by default.

#[cfg(feature = "gpu")]
mod common;

use conspire::{
    constitutive::solid::hyperelastic::NeoHookean,
    fem::{
        Model, NodalCoordinates, NodalReferenceCoordinates, NodalVelocities,
        block::Block,
        boundary::{BoundaryConditions, ConstrainAt, Displacement, Loads, Solid},
        element::stabilized::linear::Hexahedron,
        solid::{Checked, CourantFriedrichsLewy, Lumped, TimeScaleEstimate, elastic::Workers},
    },
    math::{Quantity, Tensor},
    units::{Density, Stress, Time},
};
use std::{env::var, str::FromStr, time::Instant};

type Beam = Block<NeoHookean, Hexahedron, 1, 3, 8, 8, Quantity<Density>>;

const LENGTH: f64 = 555.0;
const WIDTH: f64 = 30.0;
const YOUNGS_MODULUS: f64 = 30.0e6;
const POISSONS_RATIO: f64 = 0.3;
const DENSITY: f64 = 7.324e-4;
const GRAVITY: f64 = 32.0e5;
const FINAL_TIME: f64 = 2.0e-3;
/// The fraction of the stability limit of the straight beam that a time step is, if the
/// environment does not say.
const SCALE_FACTOR: f64 = 0.85;

fn variable<T: FromStr>(name: &str) -> Option<T> {
    var(name).ok().and_then(|value| value.parse().ok())
}

/// What `stage` gives, printing how long it took as a stage of the setup.
fn setup<T>(name: &str, stage: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = stage();
    println!("setup: {:7.3} s to {name}", start.elapsed().as_secs_f64());
    value
}

struct Cantilever {
    model: Model<Beam, 3>,
    coordinates: Vec<[f64; 3]>,
    /// The nodes of the face at x = 0.
    fixed: Vec<usize>,
    elements: usize,
}

/// The coordinates of the nodes and the nodes of the elements.
fn mesh(across: usize) -> (Vec<[f64; 3]>, Vec<[usize; 8]>) {
    let along = (LENGTH / WIDTH * across as f64).round() as usize;
    let node = move |i: usize, j: usize, k: usize| (i * (across + 1) + k) * (across + 1) + j;
    let coordinates = (0..=along)
        .flat_map(|i| {
            (0..=across).flat_map(move |k| {
                (0..=across).map(move |j| {
                    [
                        LENGTH * i as f64 / along as f64,
                        WIDTH * j as f64 / across as f64,
                        WIDTH * k as f64 / across as f64,
                    ]
                })
            })
        })
        .collect::<Vec<_>>();
    let connectivity = (0..along)
        .flat_map(|i| {
            (0..across).flat_map(move |k| {
                (0..across).map(move |j| {
                    [
                        node(i, j, k),
                        node(i + 1, j, k),
                        node(i + 1, j + 1, k),
                        node(i, j + 1, k),
                        node(i, j, k + 1),
                        node(i + 1, j, k + 1),
                        node(i + 1, j + 1, k + 1),
                        node(i, j + 1, k + 1),
                    ]
                })
            })
        })
        .collect::<Vec<_>>();
    (coordinates, connectivity)
}

fn cantilever(across: usize) -> Cantilever {
    let (coordinates, connectivity) = setup("make the mesh", || mesh(across));
    let elements = connectivity.len();
    let section = (across + 1) * (across + 1);
    let fixed = (0..section).collect();
    let reference = NodalReferenceCoordinates::from(coordinates.clone());
    let material = NeoHookean {
        shear_modulus: Stress::pascals(YOUNGS_MODULUS / (2.0 * (1.0 + POISSONS_RATIO))),
        bulk_modulus: Stress::pascals(YOUNGS_MODULUS / (3.0 * (1.0 - 2.0 * POISSONS_RATIO))),
    };
    let model = setup("build the model", || {
        let block = Beam::from((
            material,
            Density::kilograms_per_cubic_meter(DENSITY),
            connectivity,
            &reference,
        ));
        (block, reference).into()
    });
    Cantilever {
        model,
        coordinates,
        fixed,
        elements,
    }
}

/// The time step and the number of steps that reach the final time, from the estimate for the
/// straight beam.
fn time_steps(beam: &Cantilever, workers: Option<&Workers>) -> (f64, usize) {
    let time_scale = CourantFriedrichsLewy::default()
        .time_scale(
            &beam.model,
            workers,
            &NodalCoordinates::from(beam.coordinates.clone()),
        )
        .unwrap();
    let limit = 2.0 * time_scale.value();
    let scale = variable("SCALE").unwrap_or(SCALE_FACTOR);
    let steps = (FINAL_TIME / (scale * limit)).ceil() as usize;
    (FINAL_TIME / steps as f64, steps)
}

fn checked() -> Checked<CourantFriedrichsLewy> {
    Checked {
        interval: variable("INTERVAL").unwrap_or(1),
        safety: 1.0,
        ..Default::default()
    }
}

/// The weight of the beam, as a force on each of its nodes.
macro_rules! weight {
    ($beam:expr) => {
        Loads::<Solid<3>>::new()
            .body_force(
                &NodalReferenceCoordinates::from($beam.coordinates.clone()),
                &$beam.model.nodal_volumes(),
                &[0.0, -DENSITY * GRAVITY, 0.0].into(),
            )
            .unwrap()
    };
}

fn conditions(beam: &Cantilever) -> impl ConstrainAt<Solid<3>> {
    BoundaryConditions::<Solid<3>>::new()
        .fix_nodes(Displacement::<0>, beam.fixed.clone())
        .fix_nodes(Displacement::<1>, beam.fixed.clone())
        .fix_nodes(Displacement::<2>, beam.fixed.clone())
}

fn at_rest(beam: &Cantilever) -> (NodalCoordinates<3>, NodalVelocities<3>) {
    (
        beam.coordinates.clone().into(),
        vec![[0.0; 3]; beam.coordinates.len()].into(),
    )
}

fn describe_run(beam: &Cantilever, across: usize, dt: f64, steps: usize) {
    println!(
        "\n{} elements ({across} across), {} nodes, {} fixed",
        beam.elements,
        beam.coordinates.len(),
        beam.fixed.len()
    );
    println!(
        "time step {dt:.4e} s, {steps} steps to {FINAL_TIME} s, checked every {} steps",
        checked().interval
    );
}

fn report(beam: &Cantilever, steps: usize, seconds: f64) {
    println!(
        "stepping: {steps} steps in {seconds:.3} s, {:.3} ms per step, {:.1} million element-steps per second",
        1e3 * seconds / steps as f64,
        beam.elements as f64 * steps as f64 / seconds / 1e6
    );
}

/// The mean displacement in y of the sections at stations along the beam, beside how far a body
/// falls freely. The far end falls freely until what the fixed face does has travelled to it.
fn deflection(beam: &Cantilever, coordinates: &NodalCoordinates<3>, time: f64) {
    let section = beam.fixed.len();
    let along = beam.coordinates.len() / section - 1;
    println!(
        "check: at {time:.4e} s, and a free fall of {:.4}, the sections have moved in y",
        -0.5 * GRAVITY * time * time
    );
    for fraction in [0.05, 0.1, 0.25, 0.5, 0.75, 1.0] {
        let station = (fraction * along as f64).round() as usize;
        let displacement = (station * section..(station + 1) * section)
            .map(|node| coordinates[node][1].value() - beam.coordinates[node][1])
            .sum::<f64>()
            / section as f64;
        println!(
            "    at x = {:6.1}: {displacement:.4}",
            LENGTH * station as f64 / along as f64
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore]
fn on_a_device() {
    use conspire::{fem::solid::MassChoice, math::integrate::VelocityVerlet};
    use std::thread::available_parallelism;

    let across = variable("CELLS").unwrap_or(75);
    let threads =
        variable("THREADS").unwrap_or_else(|| available_parallelism().map_or(1, usize::from));
    let beam = cantilever(across);
    let Some(mut resident) = setup("put the model on the device", || {
        common::on_device(&beam.model, true)
    }) else {
        return;
    };
    let masses = setup("lump the masses", || Lumped.masses(&beam.model));
    let (loads, conditions) = setup("make the loads and conditions", || {
        (weight!(beam), conditions(&beam))
    });
    let workers = Workers::new(threads).unwrap();
    let (dt, all) = setup("estimate the time step", || {
        time_steps(&beam, Some(&workers))
    });
    let steps = variable("STEPS").map_or(all, |steps: usize| steps.min(all));
    describe_run(&beam, across, dt, all);
    let (coordinates, velocities) = at_rest(&beam);
    let mut run = setup("start the run", || {
        resident
            .explicit_dynamics(
                checked(),
                &masses,
                &VelocityVerlet::new(Time::seconds(dt)),
                Time::seconds(0.0),
                (&coordinates, &velocities),
                &loads,
                &conditions,
            )
            .map_err(common::describe)
            .unwrap()
    });
    let start = Instant::now();
    run.steps(steps).map_err(common::describe).unwrap();
    report(&beam, steps, start.elapsed().as_secs_f64());
    let (coordinates, _, _) = run.state().map_err(common::describe).unwrap();
    deflection(&beam, &coordinates, dt * steps as f64);
}

#[test]
#[ignore]
fn on_the_host() {
    use conspire::{
        fem::solid::{ElasticExplicitDynamics, Execution},
        math::integrate::VelocityVerlet,
    };

    let across = variable("CELLS").unwrap_or(75);
    let threads = variable("THREADS").unwrap_or(4);
    let chunk = variable("CHUNK").unwrap_or(10).max(1);
    let beam = cantilever(across);
    let (loads, conditions) = (weight!(beam), conditions(&beam));
    let (dt, all) = time_steps(&beam, Some(&Workers::new(threads).unwrap()));
    let steps = variable("STEPS").map_or(all, |steps: usize| steps.min(all));
    describe_run(&beam, across, dt, all);
    println!("{threads} threads, {chunk} steps to a call of the integrator");
    let integrator = VelocityVerlet::new(Time::seconds(dt));
    let mut state = at_rest(&beam);
    let mut taken = 0;
    let start = Instant::now();
    while taken < steps {
        let until = steps.min(taken + chunk);
        let time = (taken..=until)
            .map(|step| Time::seconds(dt * step as f64))
            .collect::<Vec<_>>();
        let (_, mut coordinates, mut velocities, _) = beam
            .model
            .integrate(
                Execution::Threads(threads),
                checked(),
                Lumped,
                &integrator,
                &time,
                state,
                &loads,
                &conditions,
            )
            .unwrap();
        let last = coordinates.len() - 1;
        state = (
            std::mem::replace(&mut coordinates[last], NodalCoordinates::zero(0)),
            std::mem::replace(&mut velocities[last], NodalVelocities::zero(0)),
        );
        taken = until;
    }
    report(&beam, steps, start.elapsed().as_secs_f64());
    deflection(&beam, &state.0, dt * steps as f64);
}
