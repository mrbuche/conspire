#![cfg(feature = "fem")]

//! A notched tension benchmark: a mesh that is read from an Exodus file, of NeoHookean material,
//! with its symmetry planes and its loaded end held by multipliers, and pulled in one load step
//! that Newton's method takes, on the host or on a device by cuDSS.
//!
//! The mesh is `MESH`, a path, of hexahedra (`ELEMENT=hex`, the default) or of tetrahedra
//! (`ELEMENT=tet`) in one block. The load is along `AXIS`, `z` by default, and `x` and `y` are
//! the others. The symmetry planes are the faces of the mesh at its least coordinate along
//! each of the axes in `SYMMETRY`, `x,y,z` by default, which are the plane of the notch and the
//! planes of quarter symmetry, and the loaded end is its face at its greatest coordinate along
//! `AXIS`, which is displaced by `DISPLACEMENT`, in the units of the mesh, a tenth of the length
//! along `AXIS` by default. The node sets that hold these may be named instead: `SYMMETRY_SETS`,
//! as `x:name,y:name,z:name`, and `LOAD_SET`. The material has `BULK` and `SHEAR` moduli, 13 and 3 by
//! default, and the residual that stops Newton's method is `TOLERANCE` times the shear modulus
//! and the square of the length along `AXIS`, 1e-10 by default. `DEVICE=1` solves on a
//! device, which needs the `gpu` feature, and `THREADS` is the threads the work is done on, 4 by
//! default. A run stops before it starts if the system has more than `MAX_UNKNOWNS` unknowns,
//! 3000000 by default.
//!
//! `MESH=notched.exo DEVICE=1 THREADS=8 cargo test --release -F "fem gpu" --test notched -- --ignored --nocapture`

use conspire::{
    constitutive::solid::hyperelastic::NeoHookean,
    fem::{
        Model, NodalCoordinates, Root,
        block::Block,
        boundary::{Displacement, Enforcement, Load, LoadStiffness, Rows, Solid},
        element::linear::{Hexahedron, Tetrahedron},
        solid::{NodalForcesSolid, NodalStiffnessesSolid, elastic::ElasticElements},
    },
    geometry::mesh::{Input, Mesh},
    math::{
        Execution, Tensor,
        assert::AssertionError,
        optimize::{NewtonRaphson, Tolerances},
    },
    units::{Length, Stress},
};
use std::{cell::Cell, collections::HashMap, env::var, io::Write, time::Instant};

type Hexahedra = Block<NeoHookean, Hexahedron, 8, 3, 8, 8>;
type Tetrahedra = Block<NeoHookean, Tetrahedron<1>, 1, 3, 4, 4>;

fn variable(name: &str) -> Option<String> {
    var(name).ok().filter(|value| !value.is_empty())
}

fn say(message: String) {
    println!("{message}");
    std::io::stdout().flush().unwrap();
}

fn describe(error: impl std::fmt::Debug) -> AssertionError {
    format!("{error:?}").into()
}

fn axis_of(name: &str) -> usize {
    match name.trim() {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        other => panic!("{other:?} is not an axis, which is x, y or z"),
    }
}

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

/// The nodes at the least or the greatest coordinate along an axis, within a tolerance.
fn face(coordinates: &[[f64; 3]], axis: usize, greatest: bool, tolerance: f64) -> Vec<usize> {
    let bound = coordinates.iter().map(|node| node[axis]).fold(
        if greatest { f64::MIN } else { f64::MAX },
        |bound, value| {
            if greatest {
                bound.max(value)
            } else {
                bound.min(value)
            }
        },
    );
    coordinates
        .iter()
        .enumerate()
        .filter(|(_, node)| (node[axis] - bound).abs() <= tolerance)
        .map(|(index, _)| index)
        .collect()
}

fn hold(conditions: Rows<Solid<3>>, axis: usize, node: usize, value: f64) -> Rows<Solid<3>> {
    let value = Length::meters(value);
    match axis {
        0 => conditions.add(Displacement::<0>, node, value),
        1 => conditions.add(Displacement::<1>, node, value),
        _ => conditions.add(Displacement::<2>, node, value),
    }
}

macro_rules! pull {
    ($block:ty, $mesh:expr, $constitutive:expr, $conditions:expr, $loaded:expr, $axis:expr,
     $device:expr, $threads:expr, $solver:expr) => {{
        let start = Instant::now();
        let model: Model<$block, 3> = ($mesh, $constitutive)
            .try_into()
            .map_err(describe)?;
        say(format!("the model is made in {:.2?}", start.elapsed()));
        let model = if $device {
            #[cfg(feature = "gpu")]
            {
                let device = conspire::gpu::Device::new(0).map_err(describe)?;
                model.with_device(&device, Execution::Threads($threads))
            }
            #[cfg(not(feature = "gpu"))]
            panic!("DEVICE=1 needs the gpu feature")
        } else if $threads > 1 {
            model.with_execution(Execution::Threads($threads))
        } else {
            model
        };
        say(format!(
            "pulling on {} with {} threads...",
            if $device { "a device" } else { "the host" },
            $threads
        ));
        let counting = Counting::default();
        let start = Instant::now();
        let solution = model
            .root(&$conditions, &counting, $solver)
            .map_err(describe)?;
        let elapsed = start.elapsed();
        let iterations = counting.tangents.get();
        say(format!(
            "solved in {elapsed:.2?}: {iterations} iterations, {} residuals, {:.2?} for each iteration",
            counting.residuals.get(),
            elapsed / iterations.max(1) as u32,
        ));
        let forces = model.nodal_forces(&solution).map_err(describe)?;
        let reaction: f64 = $loaded
            .iter()
            .map(|&node| forces[node][$axis].value())
            .sum();
        say(format!(
            "the force on the loaded end is {reaction:.6e}, from the nodal forces there"
        ));
    }};
}

#[test]
#[ignore]
fn notched() -> Result<(), AssertionError> {
    let path = variable("MESH").expect("MESH is the path of the Exodus file of the mesh");
    let axis = variable("AXIS").map_or(2, |axis| axis_of(&axis));
    let planes: Vec<usize> = variable("SYMMETRY")
        .unwrap_or_else(|| "x,y,z".to_string())
        .split(',')
        .map(axis_of)
        .collect();
    let named: HashMap<usize, String> = variable("SYMMETRY_SETS")
        .map(|sets| {
            sets.split(',')
                .filter_map(|set| set.split_once(':'))
                .map(|(axis, name)| (axis_of(axis), name.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let threads: usize = variable("THREADS").map_or(4, |threads| threads.parse().unwrap());
    let device = variable("DEVICE").is_some_and(|device| device == "1");
    let maximum: usize =
        variable("MAX_UNKNOWNS").map_or(3_000_000, |maximum| maximum.parse().unwrap());
    let number = |name: &str, default: f64| {
        variable(name).map_or(default, |value| value.parse::<f64>().unwrap())
    };
    let start = Instant::now();
    let mesh = Mesh::<3>::try_from(Input::Exodus(path.as_str())).map_err(describe)?;
    let coordinates: Vec<[f64; 3]> = mesh
        .coordinates()
        .iter()
        .map(|node| [node[0].value(), node[1].value(), node[2].value()])
        .collect();
    let unknowns = 3 * coordinates.len();
    let (least, greatest) = (0..3).fold(([f64::MAX; 3], [f64::MIN; 3]), |(least, greatest), a| {
        let (mut least, mut greatest) = (least, greatest);
        coordinates.iter().for_each(|node| {
            least[a] = least[a].min(node[a]);
            greatest[a] = greatest[a].max(node[a]);
        });
        (least, greatest)
    });
    let length = greatest[axis] - least[axis];
    let tolerance = 1e-9 * (0..3).map(|a| greatest[a] - least[a]).fold(0.0, f64::max);
    say(format!(
        "{path}: {} nodes, {unknowns} unknowns, read in {:.2?}; the mesh runs {least:?} to {greatest:?}",
        coordinates.len(),
        start.elapsed()
    ));
    assert!(
        unknowns <= maximum,
        "{unknowns} unknowns is more than MAX_UNKNOWNS={maximum}"
    );
    let set = |name: &str| -> Vec<usize> {
        mesh.node_sets()
            .by_name(name)
            .unwrap_or_else(|| panic!("the mesh has no node set named {name:?}"))
            .nodes()
            .to_vec()
    };
    let loaded = variable("LOAD_SET").map_or_else(
        || face(&coordinates, axis, true, tolerance),
        |name| set(&name),
    );
    let displacement = number("DISPLACEMENT", 0.1 * length);
    let mut conditions = Rows::<Solid<3>>::new(Enforcement::Multipliers);
    for &plane in &planes {
        let nodes = named.get(&plane).map_or_else(
            || face(&coordinates, plane, false, tolerance),
            |name| set(name),
        );
        say(format!(
            "the symmetry plane normal to {} has {} nodes",
            ["x", "y", "z"][plane],
            nodes.len()
        ));
        for node in nodes {
            conditions = hold(conditions, plane, node, 0.0);
        }
    }
    say(format!(
        "the loaded end has {} nodes, displaced by {displacement:e} along {}",
        loaded.len(),
        ["x", "y", "z"][axis]
    ));
    for &node in &loaded {
        conditions = hold(conditions, axis, node, displacement);
    }
    let constitutive = NeoHookean {
        bulk_modulus: Stress::pascals(number("BULK", 13.0)),
        shear_modulus: Stress::pascals(number("SHEAR", 3.0)),
    };
    let solver = NewtonRaphson {
        abs_tol: Tolerances {
            constraint: 1e-10 * length,
            residual: number("TOLERANCE", 1e-10) * number("SHEAR", 3.0) * length * length,
        },
        max_steps: variable("MAX_STEPS").map_or(25, |steps| steps.parse().unwrap()),
        ..NewtonRaphson::default()
    };
    match variable("ELEMENT").as_deref().unwrap_or("hex") {
        "hex" => pull!(
            Hexahedra,
            mesh,
            constitutive,
            conditions,
            loaded,
            axis,
            device,
            threads,
            solver
        ),
        "tet" => pull!(
            Tetrahedra,
            mesh,
            constitutive,
            conditions,
            loaded,
            axis,
            device,
            threads,
            solver
        ),
        other => panic!("{other:?} is not an element, which is hex or tet"),
    }
    Ok(())
}
