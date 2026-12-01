#![cfg(feature = "fem")]

//! The nodal stiffnesses of a model on the calling thread, and on threads.
//!
//! The benchmark is run alone, in release mode, with `THREADS` threads, 4 by default, on grids of
//! `CELLS` cells on a side, `12,24` by default:
//! `cargo test --release -F fem --test tangent -- --ignored --nocapture --test-threads=1`

use conspire::{
    constitutive::solid::hyperelastic::{NeoHookean, SaintVenantKirchhoff},
    fem::{
        Blocks, Model, NodalCoordinates, NodalReferenceCoordinates, Root,
        block::Block,
        boundary::{BoundaryConditions, ConstrainAt, Displacement, Loads, Solid},
        element::linear::Hexahedron,
        solid::{
            NodalStiffnessesSolid,
            elastic::{ElasticElements, ParallelElasticStiffnesses, Workers},
        },
    },
    math::{
        Execution, Quantity, Tensor,
        optimize::{NewtonRaphson, Tolerances},
    },
    units::{Density, Length, Stress},
};
use std::{env::var, hint::black_box, time::Instant};

type Rubber = Block<NeoHookean, Hexahedron, 8, 3, 8, 8, Quantity<Density>>;
type Steel = Block<SaintVenantKirchhoff, Hexahedron, 8, 3, 8, 8, Quantity<Density>>;

fn lattice(columns: usize, layers: usize) -> Vec<[f64; 3]> {
    (0..=layers)
        .flat_map(|k| {
            (0..=columns).flat_map(move |j| {
                (0..=columns).map(move |i| {
                    [
                        i as f64 / columns as f64,
                        j as f64 / columns as f64,
                        k as f64 / columns as f64,
                    ]
                })
            })
        })
        .collect()
}

fn slab(columns: usize, layers: std::ops::Range<usize>) -> Vec<[usize; 8]> {
    let index = |i: usize, j: usize, k: usize| (k * (columns + 1) + j) * (columns + 1) + i;
    layers
        .flat_map(|k| {
            (0..columns).flat_map(move |j| {
                (0..columns).map(move |i| {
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
        .collect()
}

fn deformed(coordinates: &[[f64; 3]], amplitude: f64) -> NodalCoordinates<3> {
    coordinates
        .iter()
        .map(|&[x, y, z]| {
            [
                x + amplitude * 3e-2 * (3.0 * y).sin(),
                y + amplitude * 2e-2 * (2.0 * z).sin(),
                z + amplitude * 4e-2 * (4.0 * x).sin(),
            ]
        })
        .collect::<Vec<_>>()
        .into()
}

fn density() -> Quantity<Density> {
    Density::kilograms_per_cubic_meter(7.8e3)
}

fn rubber() -> NeoHookean {
    NeoHookean {
        shear_modulus: Stress::pascals(3.0e9),
        bulk_modulus: Stress::pascals(13.0e9),
    }
}

fn steel() -> SaintVenantKirchhoff {
    SaintVenantKirchhoff {
        shear_modulus: Stress::pascals(80.0e9),
        bulk_modulus: Stress::pascals(160.0e9),
    }
}

fn one_block(cells: usize) -> (Model<Rubber, 3>, Vec<[f64; 3]>) {
    let coordinates = lattice(cells, cells);
    let reference = NodalReferenceCoordinates::from(coordinates.clone());
    let block = Rubber::from((rubber(), density(), slab(cells, 0..cells), &reference));
    ((block, reference).into(), coordinates)
}

fn two_blocks(cells: usize) -> (Model<Blocks<Rubber, Steel>, 3>, Vec<[f64; 3]>) {
    let coordinates = lattice(cells, 2 * cells);
    let reference = NodalReferenceCoordinates::from(coordinates.clone());
    let blocks = Blocks(
        Rubber::from((rubber(), density(), slab(cells, 0..cells), &reference)),
        Steel::from((
            steel(),
            density(),
            slab(cells, cells..2 * cells),
            &reference,
        )),
    );
    ((blocks, reference).into(), coordinates)
}

fn bits(stiffnesses: &NodalStiffnessesSolid<3>) -> Vec<(usize, usize, Vec<u64>)> {
    stiffnesses
        .iter()
        .enumerate()
        .flat_map(|(a, row)| {
            row.entries().map(move |(b, block)| {
                (
                    a,
                    b,
                    block
                        .iter()
                        .flat_map(|row| row.iter().map(|entry| entry.value().to_bits()))
                        .collect(),
                )
            })
        })
        .collect()
}

fn threaded<M: ParallelElasticStiffnesses<3>>(
    model: &M,
    scratch: &mut M::StiffnessScratch,
    threads: usize,
    nodal_coordinates: &NodalCoordinates<3>,
) -> NodalStiffnessesSolid<3> {
    let mut stiffnesses = NodalStiffnessesSolid::zero(nodal_coordinates.len());
    model
        .nodal_stiffnesses_parallel_into(
            scratch,
            &Workers::new(threads).unwrap(),
            nodal_coordinates,
            &mut stiffnesses,
        )
        .unwrap();
    stiffnesses
}

#[test]
fn the_threads_give_the_stiffnesses_of_one_thread_to_the_bit() {
    let (model, coordinates) = one_block(4);
    let nodal_coordinates = deformed(&coordinates, 1.0);
    let serial = bits(&model.nodal_stiffnesses(&nodal_coordinates).unwrap());
    assert!(serial.len() > 1000);
    for threads in [1, 2, 3, 8] {
        let mut scratch = model.stiffness_scratch();
        let found = bits(&threaded(&model, &mut scratch, threads, &nodal_coordinates));
        assert!(found == serial, "{threads} threads");
    }
}

#[test]
fn blocks_that_share_nodes_have_the_stiffnesses_of_one_thread_to_the_bit() {
    let (model, coordinates) = two_blocks(3);
    let nodal_coordinates = deformed(&coordinates, 1.0);
    let serial = bits(&model.nodal_stiffnesses(&nodal_coordinates).unwrap());
    for threads in [2, 5] {
        let mut scratch = model.stiffness_scratch();
        let found = bits(&threaded(&model, &mut scratch, threads, &nodal_coordinates));
        assert!(found == serial, "{threads} threads");
    }
}

#[test]
fn the_storage_of_a_run_serves_the_calls_after_the_first() {
    let (model, coordinates) = one_block(3);
    let mut scratch = model.stiffness_scratch();
    for amplitude in [1.0, 0.5, 2.0] {
        let nodal_coordinates = deformed(&coordinates, amplitude);
        let serial = bits(&model.nodal_stiffnesses(&nodal_coordinates).unwrap());
        let found = bits(&threaded(&model, &mut scratch, 4, &nodal_coordinates));
        assert!(found == serial, "amplitude {amplitude}");
    }
}

fn pulled(model: Model<Rubber, 3>, cells: usize) -> NodalCoordinates<3> {
    let face = (cells + 1) * (cells + 1);
    let nodes = face * (cells + 1);
    let bottom = 0..face;
    let conditions = BoundaryConditions::<Solid<3>>::new()
        .fix_nodes(Displacement::<0>, bottom.clone())
        .fix_nodes(Displacement::<1>, bottom.clone())
        .fix_nodes(Displacement::<2>, bottom)
        .prescribe_nodes(Displacement::<2>, nodes - face..nodes, Length::meters(0.01));
    let solver = NewtonRaphson {
        abs_tol: Tolerances {
            constraint: 1e-9,
            residual: 1e-3,
        },
        ..NewtonRaphson::default()
    };
    model
        .root(&conditions, &Loads::<Solid<3>, ()>::new(), solver)
        .unwrap()
}

fn coordinate_bits(coordinates: &NodalCoordinates<3>) -> Vec<u64> {
    coordinates
        .iter()
        .flat_map(|node| node.iter().map(|component| component.value().to_bits()))
        .collect()
}

#[test]
fn a_newton_solve_with_threads_has_the_coordinates_of_one_thread_to_the_bit() {
    let cells = 4;
    let serial = coordinate_bits(&pulled(one_block(cells).0, cells));
    for execution in [Execution::Threads(1), Execution::Threads(3)] {
        let model = one_block(cells).0.with_execution(execution);
        assert!(
            coordinate_bits(&pulled(model, cells)) == serial,
            "{execution:?}"
        );
    }
}

fn variable(name: &str, default: &str) -> String {
    var(name).unwrap_or_else(|_| default.to_string())
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn time_of(mut operation: impl FnMut()) -> f64 {
    operation();
    median(
        (0..5)
            .map(|_| {
                let start = Instant::now();
                operation();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

#[test]
#[ignore]
fn tangent_assembly() {
    let threads: usize = variable("THREADS", "4").parse().unwrap();
    println!("\nthreads: {threads}");
    for cells in variable("CELLS", "12,24")
        .split(',')
        .filter_map(|cells| cells.parse::<usize>().ok())
    {
        let (model, coordinates) = one_block(cells);
        let nodal_coordinates = deformed(&coordinates, 1.0);
        let serial = time_of(|| {
            black_box(model.nodal_stiffnesses(&nodal_coordinates).unwrap());
        });
        let mut scratch = model.stiffness_scratch();
        let workers = Workers::new(threads).unwrap();
        let parallel = time_of(|| {
            let mut stiffnesses = NodalStiffnessesSolid::zero(nodal_coordinates.len());
            model
                .nodal_stiffnesses_parallel_into(
                    &mut scratch,
                    &workers,
                    &nodal_coordinates,
                    &mut stiffnesses,
                )
                .unwrap();
            black_box(stiffnesses);
        });
        println!(
            "{:>8} hexahedra: serial {serial:9.2} ms, {threads} threads {parallel:9.2} ms, {:.1}x",
            cells.pow(3),
            serial / parallel
        );
        let start = Instant::now();
        black_box(pulled(one_block(cells).0, cells));
        let serial = start.elapsed().as_secs_f64();
        let model = one_block(cells)
            .0
            .with_execution(Execution::Threads(threads));
        let start = Instant::now();
        black_box(pulled(model, cells));
        let parallel = start.elapsed().as_secs_f64();
        println!(
            "{:>8} hexahedra: a Newton solve on the host {serial:7.2} s, with {threads} threads {parallel:7.2} s",
            cells.pow(3),
        );
    }
}
