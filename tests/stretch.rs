#![cfg(feature = "fem")]

//! A large version of `temporary_hyperelastic`: a box of hexahedra of NeoHookean material,
//! stretched to 14 times its length (a strain of 13) by holding its two faces along x with
//! multipliers, in a uniaxial stress state whose solution is the same at every size.
//!
//! The grid is `CELLS` hexahedra on a side, 16 by default, solved on `THREADS` threads, 4 by
//! default, and with `DEVICE=1` on a device, which needs the `gpu` feature. `ELIMINATION=1` holds
//! the faces by elimination instead of by multipliers, and `CHECK=0` skips the comparison of every
//! deformation gradient with the uniaxial solution. A run stops before it starts if the system has
//! more than `MAX_UNKNOWNS` unknowns, 3000000 by default, so that it does not take the memory of
//! the machine by accident.
//!
//! `CELLS=64 THREADS=8 DEVICE=1 cargo test --release -F "fem gpu" --test stretch -- --ignored --nocapture`

use conspire::{
    constitutive::solid::{
        elastic::AppliedLoad as AppliedDeformation,
        hyperelastic::{Minimize as _, NeoHookean},
    },
    fem::{
        Model, NodalCoordinates, Root,
        block::{Block, solid::SolidElements},
        boundary::{ConstrainAt, Displacement, Enforcement, Load, LoadStiffness, Rows, Solid},
        element::linear::Hexahedron,
        solid::{NodalForcesSolid, NodalStiffnessesSolid},
    },
    geometry::{
        Coordinates,
        mesh::{Connectivity, Mesh},
    },
    math::{Execution, Tensor, assert::AssertionError, optimize::NewtonRaphson},
    units::{Length, Stress},
};
use std::{cell::Cell, env::var, io::Write, time::Instant};

type Hex = Block<NeoHookean, Hexahedron, 8, 3, 8, 8>;

const STRAIN: f64 = 13.0;

#[derive(Default)]
struct Counting {
    residuals: Cell<usize>,
    tangents: Cell<usize>,
}

impl Load<NodalCoordinates<3>, NodalForcesSolid<3>> for Counting {
    fn subtract_from(
        &self,
        _state: &NodalCoordinates<3>,
        _residual: &mut NodalForcesSolid<3>,
    ) -> Result<(), String> {
        self.residuals.set(self.residuals.get() + 1);
        Ok(())
    }
}

impl LoadStiffness<NodalCoordinates<3>, NodalStiffnessesSolid<3>> for Counting {
    fn add_stiffness_to(
        &self,
        _state: &NodalCoordinates<3>,
        _tangent: &mut NodalStiffnessesSolid<3>,
    ) -> Result<(), String> {
        self.tangents.set(self.tangents.get() + 1);
        Ok(())
    }
}

fn variable(name: &str, default: &str) -> String {
    var(name).unwrap_or_else(|_| default.to_string())
}

fn say(message: String) {
    println!("{message}");
    std::io::stdout().flush().unwrap();
}

fn describe(error: impl std::fmt::Debug) -> AssertionError {
    format!("{error:?}").into()
}

fn grid(cells: usize) -> (Vec<[f64; 3]>, Vec<[usize; 8]>) {
    let side = cells + 1;
    let step = 1.0 / cells as f64;
    let index = |i: usize, j: usize, k: usize| (k * side + j) * side + i;
    let coordinates = (0..side)
        .flat_map(|k| {
            (0..side).flat_map(move |j| {
                (0..side).map(move |i| {
                    [
                        i as f64 * step - 0.5,
                        j as f64 * step - 0.5,
                        k as f64 * step - 0.5,
                    ]
                })
            })
        })
        .collect();
    let connectivity = (0..cells)
        .flat_map(|k| {
            (0..cells).flat_map(move |j| {
                (0..cells).map(move |i| {
                    [
                        index(i, j, k),
                        index(i + 1, j, k),
                        index(i + 1, j + 1, k),
                        index(i, j + 1, k),
                        index(i, j, k + 1),
                        index(i + 1, j, k + 1),
                        index(i + 1, j + 1, k + 1),
                        index(i, j + 1, k + 1),
                    ]
                })
            })
        })
        .collect();
    (coordinates, connectivity)
}

#[test]
#[ignore]
fn stretch() -> Result<(), AssertionError> {
    let cells: usize = variable("CELLS", "16").parse().unwrap();
    let threads: usize = variable("THREADS", "4").parse().unwrap();
    let device = variable("DEVICE", "0") == "1";
    let enforcement = if variable("ELIMINATION", "0") == "1" {
        Enforcement::Elimination
    } else {
        Enforcement::Multipliers
    };
    let check = variable("CHECK", "1") != "0";
    let maximum: usize = variable("MAX_UNKNOWNS", "3000000").parse().unwrap();
    let side = cells + 1;
    let (nodes, elements) = (side.pow(3), cells.pow(3));
    let unknowns = 3 * nodes;
    let entries = 243 * nodes;
    say(format!(
        "{cells}^3 = {elements} hexahedra, {nodes} nodes, {unknowns} unknowns, about {entries} entries: the pattern alone is about {:.1} GB on the host, and a device holds about {:.1} GB of them",
        16.0 * entries as f64 * 1e-9,
        12.0 * entries as f64 * 1e-9,
    ));
    assert!(
        unknowns <= maximum,
        "{unknowns} unknowns is more than MAX_UNKNOWNS={maximum}, which is set to stop a run that takes the memory of the machine"
    );
    let start = Instant::now();
    let (coordinates, connectivity) = grid(cells);
    let reference = coordinates.clone();
    let mesh = Mesh::from((
        vec![Connectivity::Hexahedral(connectivity.into())],
        Coordinates::<3>::from(coordinates),
    ));
    let constitutive = NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    };
    let model: Model<Hex, 3> = (mesh, constitutive.clone()).try_into().map_err(describe)?;
    say(format!("the model is made in {:.2?}", start.elapsed()));
    let node = |i: usize, j: usize, k: usize| (k * side + j) * side + i;
    let hold = |node: usize, direction: usize, target: f64| {
        Length::meters(target - reference[node][direction])
    };
    let faces = (0..side).flat_map(|k| (0..side).map(move |j| (j, k)));
    let conditions = faces
        .flat_map(|(j, k)| [node(0, j, k), node(cells, j, k)])
        .fold(Rows::<Solid<3>>::new(enforcement), |conditions, node| {
            let x = reference[node][0];
            let target = if x > 0.0 { x + STRAIN } else { x };
            conditions.add(Displacement::<0>, node, hold(node, 0, target))
        });
    let (a, b) = (node(0, 0, 0), node(0, cells, 0));
    let conditions = conditions
        .prescribe_node_by(enforcement, Displacement::<1>, a, hold(a, 1, -0.5))
        .prescribe_node_by(enforcement, Displacement::<2>, a, hold(a, 2, -0.5))
        .prescribe_node_by(enforcement, Displacement::<2>, b, hold(b, 2, -0.5));
    let model = if device {
        #[cfg(feature = "gpu")]
        {
            let device = conspire::gpu::Device::new(0).map_err(describe)?;
            model.with_device(&device, Execution::Threads(threads))
        }
        #[cfg(not(feature = "gpu"))]
        panic!("DEVICE=1 needs the gpu feature")
    } else if threads > 1 {
        model.with_execution(Execution::Threads(threads))
    } else {
        model
    };
    say(format!(
        "solving on {} with {threads} threads, the faces held by {enforcement:?}...",
        if device { "a device" } else { "the host" }
    ));
    let start = Instant::now();
    let counting = Counting::default();
    let solution = model
        .root(&conditions, &counting, NewtonRaphson::default())
        .map_err(describe)?;
    let elapsed = start.elapsed();
    let iterations = counting.tangents.get();
    say(format!(
        "solved in {elapsed:.2?}: {iterations} iterations, {} residuals, {:.2?} for each iteration",
        counting.residuals.get(),
        elapsed / iterations.max(1) as u32,
    ));
    if check {
        let start = Instant::now();
        let expected = constitutive
            .minimize(
                AppliedDeformation::UniaxialStress(STRAIN + 1.0),
                NewtonRaphson::default(),
            )
            .map_err(describe)?;
        let mut worst = 0.0_f64;
        model
            .blocks()
            .deformation_gradients(&solution)
            .iter()
            .for_each(|element| {
                element.iter().for_each(|found| {
                    found
                        .iter()
                        .zip(expected.iter())
                        .for_each(|(found, expected)| {
                            found
                                .iter()
                                .zip(expected.iter())
                                .for_each(|(found, expected)| {
                                    worst = worst.max((found.value() - expected.value()).abs())
                                })
                        })
                })
            });
        say(format!(
            "the largest difference of a deformation gradient from the uniaxial one is {worst:.1e} ({:.2?})",
            start.elapsed()
        ));
        assert!(worst < 1e-6, "the solution is not the uniaxial one");
    }
    Ok(())
}
