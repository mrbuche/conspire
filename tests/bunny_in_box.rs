//! A bunny in a box, meshed with all hexahedra on the dual of an octree and conformed to both.
//!
//! The tests are ignored: they read the bunny from `BUNNY_STL` (a closed surface) and write the
//! conformed mesh as `bunny_in_box_scale_<scale>.vtu` to `BUNNY_OUT` (the current directory by
//! default), with the materials as the `MaterialId` cell data, 1 for the box and 2 for the bunny.
//! Run one at a time, as each uses every thread:
//!
//! ```text
//! BUNNY_STL=bunny_smoothed.stl cargo test --release --features geometry --test bunny_in_box \
//!     scale_8 -- --ignored --nocapture
//! ```
#![cfg(feature = "geometry")]

use conspire::{
    geometry::{
        Coordinate,
        mesh::{Interfaces, Output, Tessellation, Verdict, Vtk, Watertight},
        ntree::Balancing,
        solid::Partition,
    },
    io::{Write, write::Compression},
    math::Tensor,
};
use std::{env::var, path::Path, time::Instant};

/// The bunny is shrunk about its center by this much, in a box sized by the original bunny.
const SHRINK: f64 = 0.5;

/// The outside material reaches this far past the box, relative to the original bunny, so that
/// the surface of the box is an interface that is conformed like the surface of the bunny.
const MARGIN: f64 = 0.4;

fn box_around(low: [f64; 3], high: [f64; 3]) -> Watertight {
    let corners = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ];
    let points: Vec<Coordinate<3>> = corners
        .iter()
        .map(|c| {
            [0, 1, 2]
                .map(|a| if c[a] == 0 { low[a] } else { high[a] })
                .into()
        })
        .collect();
    let faces: Vec<[usize; 3]> = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 6, 2],
        [3, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    Watertight::new(Tessellation::from((faces, points))).unwrap()
}

/// The outside, the box and the bunny, in the order they are drawn.
fn solids() -> Vec<Watertight> {
    let path = var("BUNNY_STL").expect("BUNNY_STL names the bunny surface");
    let bunny = Tessellation::try_from(Path::new(&path)).unwrap();
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for point in bunny.mesh().coordinates().iter() {
        for axis in 0..3 {
            low[axis] = low[axis].min(point[axis].value());
            high[axis] = high[axis].max(point[axis].value());
        }
    }
    let center = [0, 1, 2].map(|a| 0.5 * (low[a] + high[a]));
    let longest = (0..3).map(|a| high[a] - low[a]).fold(0.0, f64::max);
    let points: Vec<Coordinate<3>> = bunny
        .mesh()
        .coordinates()
        .iter()
        .map(|p| {
            [0, 1, 2]
                .map(|a| center[a] + SHRINK * (p[a].value() - center[a]))
                .into()
        })
        .collect();
    let faces: Vec<[usize; 3]> = bunny
        .mesh()
        .connectivities()
        .iter()
        .flatten()
        .map(|n| [n[0], n[1], n[2]])
        .collect();
    let corner = |s: f64| [0, 1, 2].map(|a| center[a] + s * longest);
    let outer = |s: f64| [0, 1, 2].map(|a| center[a] + s * (1.0 + MARGIN) * longest);
    vec![
        box_around(outer(-1.0), outer(1.0)),
        box_around(corner(-1.0), corner(1.0)),
        Watertight::new(Tessellation::from((faces, points))).unwrap(),
    ]
}

fn seconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

fn bunny_in_box(scale: f64) {
    let total = Instant::now();
    let start = Instant::now();
    let solids = solids();
    let interfaces = Interfaces::new(&solids).unwrap();
    let partition = Partition::new(solids);
    println!("interfaces: {:.1} s", seconds(start));
    let start = Instant::now();
    let (background, _) = interfaces
        .dual_background(Balancing::Strong(1), &[3.0, 3.0, scale], None)
        .unwrap();
    println!("dual background: {:.1} s", seconds(start));
    let start = Instant::now();
    let mut mesh = background.label_by_partition(&partition).unwrap();
    drop(background);
    let staircase: Vec<usize> = mesh.iter().map(|block| block.iter().count()).collect();
    println!(
        "labeled: {:.1} s, elements of the outside, box and bunny {staircase:?}",
        seconds(start)
    );
    let start = Instant::now();
    mesh.conform(&interfaces).unwrap();
    println!("conformed: {:.1} s", seconds(start));
    mesh.remove_blocks(&[0]);
    let mut qualities: Vec<f64> = mesh
        .minimum_scaled_jacobians()
        .iter()
        .flatten()
        .copied()
        .collect();
    qualities.sort_by(f64::total_cmp);
    let counts: Vec<usize> = mesh.iter().map(|block| block.iter().count()).collect();
    let volumes: Vec<f64> = mesh.volumes().iter().map(|b| b.iter().sum()).collect();
    println!(
        "elements of the box and bunny {counts:?}, total {}",
        qualities.len()
    );
    println!(
        "minimum scaled Jacobian: lowest {:.3}, 0.1% {:.3}, 1% {:.3}, median {:.3}, below 0.05 {}",
        qualities[0],
        qualities[qualities.len() / 1000],
        qualities[qualities.len() / 100],
        qualities[qualities.len() / 2],
        qualities.iter().filter(|&&q| q < 0.05).count()
    );
    println!("volumes of the box and bunny {volumes:?}");
    let start = Instant::now();
    let directory = var("BUNNY_OUT").unwrap_or_else(|_| String::from("."));
    mesh.write(Output::Vtk(Vtk::UnstructuredGrid(Compression::Off(
        format!("{directory}/bunny_in_box_scale_{scale}.vtu"),
    ))))
    .unwrap();
    println!("written: {:.1} s", seconds(start));
    println!("total: {:.1} s", seconds(total));
}

#[test]
#[ignore = "reads BUNNY_STL and writes a mesh"]
fn scale_3() {
    bunny_in_box(3.0)
}

#[test]
#[ignore = "reads BUNNY_STL and writes a mesh"]
fn scale_8() {
    bunny_in_box(8.0)
}

#[test]
#[ignore = "reads BUNNY_STL and writes a mesh"]
fn scale_16() {
    bunny_in_box(16.0)
}

#[test]
#[ignore = "reads BUNNY_STL and writes a mesh"]
fn scale_32() {
    bunny_in_box(32.0)
}

#[test]
#[ignore = "reads BUNNY_STL and writes a mesh"]
fn scale_64() {
    bunny_in_box(64.0)
}

#[test]
#[ignore = "reads BUNNY_STL and counts elements"]
fn count_against_scale() {
    let solids = solids();
    let interfaces = Interfaces::new(&solids).unwrap();
    let partition = Partition::new(solids);
    for scale in [2.0, 4.0, 8.0, 16.0, 32.0] {
        let start = Instant::now();
        let (background, _) = interfaces
            .dual_background(Balancing::Strong(1), &[scale; 3], None)
            .unwrap();
        let mesh = background.label_by_partition(&partition).unwrap();
        let counts: Vec<usize> = mesh.iter().map(|block| block.iter().count()).collect();
        println!(
            "scale {scale}: elements of the outside, box and bunny {counts:?}, {:.1} s",
            seconds(start)
        );
    }
}
