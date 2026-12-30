use super::super::{
    super::{
        DelaunayError,
        carve::test::{boundary, volume},
    },
    Boundary, ConformReport, Delaunay, Facets, Interior, InteriorReport, MeshRefinement, Sizing,
    test::{bent, schonhardt, slit, surface, tetrahedron, torus, turned},
};
use crate::{
    geometry::mesh::{
        Improvement, Mesh, Watertight,
        test::{cuboid, sphere, watertight},
    },
    math::{
        CrossProduct, Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Angle, Length},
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

fn inside(
    solid: &Watertight,
    interior: Interior,
) -> Result<(Mesh<3>, ConformReport, InteriorReport), DelaunayError> {
    let refinement = MeshRefinement {
        interior: Some(interior),
        ..Default::default()
    };
    let (mesh, report, refined) =
        Delaunay::refined_mesh(solid, Boundary::Exact, 10_000, refinement)?;
    assert!(refined.facets.is_none());
    Ok((mesh, report, refined.interior.unwrap_or_default()))
}

fn meshed(solid: &Watertight) -> Result<(), AssertionError> {
    meshed_with(solid, None).map(|_| ())
}

fn meshed_with(
    solid: &Watertight,
    interior: Option<Interior>,
) -> Result<(Mesh<3>, usize), AssertionError> {
    let (mesh, report, inside) = match interior {
        Some(interior) => inside(solid, interior)?,
        None => {
            let (mesh, report) = Delaunay::conforming_mesh(solid, Boundary::Exact, 10_000)?;
            (mesh, report, InteriorReport::default())
        }
    };
    assert!(report.unrecovered.is_empty());
    let nodes = solid.mesh().coordinates();
    assert_eq!(
        mesh.coordinates().len(),
        nodes.len()
            + report.added
            + inside.added
            + report.repair.map_or(0, |repair| repair.inserted)
    );
    assert!(
        mesh.invalid_tetrahedra().unwrap().is_empty(),
        "{:?}",
        report.repair
    );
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
    Ok((mesh, inside.added))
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
    Assert::default().eq_within_tols(hollow.enclosed_volume(), &Quantity::new(63.0))?;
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

fn ball() -> Result<Watertight, AssertionError> {
    Ok(sphere(10, 20, 1.0).try_into()?)
}

#[test]
fn points_inside_a_surface_leave_its_triangles_and_volume_as_they_are() -> Result<(), AssertionError>
{
    let mut added = 0;
    for solid in [
        ball()?,
        torus(16, 8),
        cubes(&[([0.0; 3], 1.0, false)]),
        bent(),
    ] {
        added += meshed_with(&solid, Some(Interior::new()))?.1;
    }
    assert!(added > 400, "{added}");
    let hollow = cubes(&[([0.0; 3], 2.0, false), ([0.0; 3], 1.0, true)]);
    meshed_with(&hollow, Some(Interior::new()))?;
    Ok(())
}

#[test]
fn no_points_asked_for_inside_gives_the_mesh_that_there_is_without() -> Result<(), AssertionError> {
    let solid = ball()?;
    let (plain, report) = Delaunay::conforming_mesh(&solid, Boundary::Exact, 10_000)?;
    let (same, again, inside) = inside(&solid, Interior::new().points(0))?;
    assert_eq!(inside.added, 0);
    assert!(inside.limited);
    assert_eq!(report, again);
    assert_eq!(plain.coordinates().len(), same.coordinates().len());
    for (a, b) in plain.coordinates().iter().zip(same.coordinates()) {
        assert!((a - b).norm().value() == 0.0);
    }
    assert_eq!(volume(&plain), volume(&same));
    assert_eq!(boundary(&plain), boundary(&same));
    Ok(())
}

#[test]
fn the_limits_and_the_size_are_what_is_asked() -> Result<(), AssertionError> {
    let solid = ball()?;
    let refine = |interior: Interior| -> Result<InteriorReport, AssertionError> {
        Ok(inside(&solid, interior)?.2)
    };
    let few = refine(Interior::new().points(25))?;
    assert!(few.added == 25 && few.limited && few.left > 0);
    let once = refine(Interior::new().rounds(1))?;
    assert!(once.rounds == 1 && once.limited);
    let all = refine(Interior::new())?;
    assert!(all.added > 100 && !all.limited && all.left == 0);
    let large = refine(Interior::new().size(Sizing::Uniform(Length::meters(10.0))))?;
    assert_eq!(large.added, 0);
    let small = refine(
        Interior::new()
            .size(Sizing::Uniform(Length::meters(0.08)))
            .points(2_000),
    )?;
    assert!(small.added > all.added, "{} {}", small.added, all.added);
    let loose = refine(Interior::new().ratio(3.0))?;
    assert!(loose.added < all.added, "{} {}", loose.added, all.added);
    Ok(())
}

#[test]
fn a_setting_that_is_not_positive_and_finite_is_refused() -> Result<(), AssertionError> {
    let solid = ball()?;
    for interior in [
        Interior::new().ratio(0.0),
        Interior::new().ratio(f64::NAN),
        Interior::new().spacing(-1.0),
        Interior::new().spacing(f64::INFINITY),
        Interior::new().size(Sizing::Uniform(Length::meters(0.0))),
        Interior::new().size(Sizing::Uniform(Length::meters(f64::NAN))),
    ] {
        assert_eq!(inside(&solid, interior).err(), Some(DelaunayError::Invalid));
    }
    assert_eq!(
        Delaunay::refined_mesh(&solid, Boundary::Features, 10_000, Default::default()).err(),
        Some(DelaunayError::Unsupported)
    );
    Ok(())
}

#[test]
fn the_angles_of_what_is_filled_can_be_raised_without_moving_the_surface()
-> Result<(), AssertionError> {
    let solid = ball()?;
    let (mut mesh, _, _) = inside(&solid, Interior::new())?;
    let whole = volume(&mesh);
    let surface = boundary(&mesh);
    let report = mesh
        .improve_tetrahedra(Improvement::default())
        .map_err(|error| AssertionError::from(error.to_string().as_str()))?;
    assert!(report.surface_moved.value() == 0.0);
    assert!(report.after > report.before, "{report:?}");
    assert!((volume(&mesh) - whole).abs() < 1e-9 * whole);
    assert_eq!(boundary(&mesh), surface);
    Ok(())
}

fn slender(mesh: &Mesh<3>) -> usize {
    let nodes = mesh.coordinates();
    boundary(mesh)
        .into_iter()
        .filter(|&[a, b, c]| {
            let [a, b, c] = [a, b, c].map(|node| &nodes[node]);
            let lengths = [b - a, c - b, a - c].map(|edge| edge.norm().value());
            let twice_area = (b - a).cross(&(c - a)).norm().value();
            let radius = lengths.iter().product::<f64>() / (2.0 * twice_area);
            radius > 1.5 * lengths.into_iter().fold(f64::INFINITY, f64::min)
        })
        .count()
}

#[test]
fn facets_are_refined_where_asked_and_the_surface_keeps_its_shape() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [8.0, 1.0, 1.0]));
    let (conforming, _) = Delaunay::conforming_mesh(&solid, Boundary::Exact, 10_000)?;
    assert!(slender(&conforming) > 0);
    for interior in [None, Some(Interior::new())] {
        let refinement = MeshRefinement {
            facets: Some(Facets::new()),
            interior,
        };
        let (mesh, report, refined) =
            Delaunay::refined_mesh(&solid, Boundary::Exact, 10_000, refinement)?;
        let facets = refined.facets.ok_or("the facets were not reported")?;
        assert_eq!((facets.sharp, facets.left, facets.limited), (0, 0, false));
        assert_eq!(
            mesh.coordinates().len(),
            solid.mesh().coordinates().len()
                + report.added
                + facets.points
                + facets.splits
                + refined.interior.map_or(0, |interior| interior.added)
        );
        assert_eq!(slender(&mesh), 0);
        let whole = solid.enclosed_volume().value();
        assert!((volume(&mesh) - whole).abs() < 1e-9 * whole);
    }
    Ok(())
}

#[test]
fn nothing_asked_for_gives_the_conforming_mesh() -> Result<(), AssertionError> {
    let solid = bent();
    let (conforming, _) = Delaunay::conforming_mesh(&solid, Boundary::Exact, 10_000)?;
    let (mesh, _, refined) =
        Delaunay::refined_mesh(&solid, Boundary::Exact, 10_000, Default::default())?;
    assert_eq!(refined, Default::default());
    assert_eq!(mesh.coordinates().len(), conforming.coordinates().len());
    assert_eq!(boundary(&mesh), boundary(&conforming));
    Ok(())
}

#[test]
fn a_segment_that_refining_the_facets_leaves_encroached_is_named() -> Result<(), AssertionError> {
    let points = [
        [0.0, 0.0, 0.0],
        [7.0, 0.0, 0.0],
        [7.0, 3.0, 0.0],
        [0.0, 1.0, 0.0],
        [7.0, 3.0, 1.0],
    ]
    .map(|point| point.map(|coordinate| coordinate + 1e14));
    let solid = surface(
        &points,
        &[
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
    );
    Delaunay::conforming_mesh(&solid, Boundary::Exact, 10_000)?;
    let refinement = MeshRefinement {
        facets: Some(Facets::new()),
        ..Default::default()
    };
    assert_eq!(
        Delaunay::refined_mesh(&solid, Boundary::Exact, 10_000, refinement).err(),
        Some(DelaunayError::UnrecoveredSegment([3, 4]))
    );
    Ok(())
}

#[test]
fn a_ratio_of_facets_below_the_square_root_of_two_is_refused() {
    let solid = tetrahedron();
    for ratio in [1.4, 0.0, -1.0, f64::NAN, f64::INFINITY] {
        let refinement = MeshRefinement {
            facets: Some(Facets::new().ratio(ratio)),
            ..Default::default()
        };
        assert_eq!(
            Delaunay::refined_mesh(&solid, Boundary::Exact, 10_000, refinement).err(),
            Some(DelaunayError::Invalid),
            "{ratio}"
        );
    }
}
