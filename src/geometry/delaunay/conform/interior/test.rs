use super::super::{
    super::{
        DelaunayError,
        carve::test::{boundary, volume},
    },
    Boundary, Delaunay,
    test::{bent, schonhardt, slit, surface, tetrahedron, torus, turned},
};
use crate::{
    geometry::mesh::{Mesh, Watertight},
    math::{CrossProduct, Tensor, assert::AssertionError},
    units::Angle,
};
use alloc::collections::BTreeMap;

fn area<'a>(faces: impl IntoIterator<Item = &'a [usize; 3]>, mesh: &Mesh<3>) -> f64 {
    let nodes = mesh.coordinates();
    faces
        .into_iter()
        .map(|&[a, b, c]| {
            (&nodes[b] - &nodes[a])
                .cross(&(&nodes[c] - &nodes[a]))
                .norm()
                .value()
                / 2.0
        })
        .sum()
}

fn meshed(solid: &Watertight) -> Result<(), AssertionError> {
    let (mesh, report) = Delaunay::conforming_mesh(solid, Boundary::Exact, 10_000)?;
    assert!(report.unrecovered.is_empty());
    let nodes = solid.mesh().coordinates();
    assert_eq!(mesh.coordinates().len(), nodes.len() + report.added);
    for (node, point) in nodes.iter().zip(mesh.coordinates()) {
        assert!((node - point).norm().value() == 0.0);
    }
    let whole = solid.enclosed_volume().value();
    let found = volume(&mesh);
    assert!((found - whole).abs() < 1e-9 * whole, "{found} {whole}");
    let faces = boundary(&mesh);
    let mut edges = BTreeMap::<[usize; 2], usize>::new();
    faces.iter().for_each(|&[a, b, c]| {
        [[a, b], [b, c], [c, a]].into_iter().for_each(|mut edge| {
            edge.sort_unstable();
            *edges.entry(edge).or_default() += 1
        })
    });
    assert!(edges.values().all(|&count| count % 2 == 0));
    let of_faces = area(&faces, &mesh);
    let of_surface = area(solid.faces(), &mesh);
    assert!(
        (of_faces - of_surface).abs() < 1e-9 * of_surface,
        "{of_faces} {of_surface}"
    );
    Ok(())
}

fn cube(
    center: [f64; 3],
    half: f64,
    inward: bool,
    offset: usize,
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let points = (0..8)
        .map(|corner| {
            core::array::from_fn(|axis| {
                center[axis] + half * if (corner >> axis) & 1 == 0 { -1.0 } else { 1.0 }
            })
        })
        .collect();
    let faces = [
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 7],
        [4, 7, 6],
        [0, 1, 5],
        [0, 5, 4],
        [2, 6, 7],
        [2, 7, 3],
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 7],
        [1, 7, 5],
    ]
    .into_iter()
    .map(|[a, b, c]| {
        let [a, b, c] = [a, b, c].map(|node| node + offset);
        if inward { [a, c, b] } else { [a, b, c] }
    })
    .collect();
    (points, faces)
}

fn cubes(of: &[([f64; 3], f64, bool)]) -> Watertight {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    of.iter().for_each(|&(center, half, inward)| {
        let (own_points, own_faces) = cube(center, half, inward, points.len());
        points.extend(own_points);
        faces.extend(own_faces)
    });
    surface(&points, &faces)
}

#[test]
fn a_surface_is_filled_with_tetrahedra_that_have_its_triangles() -> Result<(), AssertionError> {
    for solid in [
        tetrahedron(),
        cubes(&[([0.0; 3], 1.0, false)]),
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        turned(&slit(), Angle::radians(0.37)),
        turned(&bent(), Angle::radians(0.37)),
    ] {
        meshed(&solid)?;
    }
    Ok(())
}

#[test]
fn the_hollow_within_a_shell_is_left_out() -> Result<(), AssertionError> {
    let hollow = cubes(&[([0.0; 3], 2.0, false), ([0.3, 0.1, -0.2], 0.5, true)]);
    assert_eq!(hollow.enclosed_volume().value(), 63.0);
    meshed(&hollow)?;
    meshed(&cubes(&[
        ([0.0; 3], 3.0, false),
        ([0.0; 3], 2.0, true),
        ([0.1, 0.0, 0.0], 1.0, false),
    ]))
}

#[test]
fn separate_solids_are_both_filled() -> Result<(), AssertionError> {
    meshed(&cubes(&[
        ([0.0; 3], 1.0, false),
        ([3.0, 0.5, 0.0], 0.5, false),
    ]))
}

#[test]
fn features_are_not_supported_yet() {
    assert!(matches!(
        Delaunay::conforming_mesh(&tetrahedron(), Boundary::Features, 10),
        Err(DelaunayError::Unsupported)
    ));
}

#[test]
fn too_few_points_leave_a_segment_that_is_named() {
    assert!(matches!(
        Delaunay::conforming_mesh(&schonhardt(), Boundary::Exact, 0),
        Err(DelaunayError::UnrecoveredSegment(_))
    ));
}
