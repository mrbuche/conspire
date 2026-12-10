use super::{
    prism_tets,
    targeted::test::{cylinder, oblique_ridge},
};
use crate::geometry::ntree::sizing::test::ROOT_MARGIN;
use crate::{
    geometry::{
        Coordinates,
        mesh::{
            Connectivity, Dualization, Fitting, Mesh, Tessellation, Verdict, Watertight,
            tessellation::from::test::tessellation,
            test::{octahedron, sphere, watertight},
        },
        ntree::{Balance, Balancing, CurvatureSizing, Octree, Pairing},
    },
    math::{
        FxHashMap, FxHashSet, Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
};
use core::array::from_fn;

fn core() -> Mesh<3> {
    let coordinates = Coordinates::from(vec![
        [0.4, 0.4, 0.4],
        [0.6, 0.4, 0.4],
        [0.6, 0.6, 0.4],
        [0.4, 0.6, 0.4],
        [0.4, 0.4, 0.6],
        [0.6, 0.4, 0.6],
        [0.6, 0.6, 0.6],
        [0.4, 0.6, 0.6],
    ]);
    let connectivities = vec![Connectivity::Hexahedral(
        vec![[0, 1, 2, 3, 4, 5, 6, 7]].into(),
    )];
    (connectivities, coordinates).into()
}

#[test]
fn buffer_captures_corners() -> Result<(), AssertionError> {
    let mesh = core().buffer_hexes(&watertight(tessellation()), Fitting::Soft)?;
    assert_eq!(mesh.coordinates().len(), 16);
    assert_eq!(mesh.number_of_element_blocks(), 1);
    assert_eq!(mesh.iter().flatten().count(), 7);
    let coordinates = mesh.coordinates();
    let corners: FxHashSet<[u8; 3]> = (8..16)
        .map(|node| {
            let point = &coordinates[node];
            point.iter().for_each(|&entry| {
                assert!(
                    (entry.value() - entry.value().round()).abs() < 0.05,
                    "layer node off corner: {point}"
                )
            });
            [
                point[0].value().round() as u8,
                point[1].value().round() as u8,
                point[2].value().round() as u8,
            ]
        })
        .collect();
    assert_eq!(corners.len(), 8);
    let worst = mesh
        .minimum_scaled_jacobians()
        .iter()
        .flatten()
        .fold(Scalar::INFINITY, |worst, &quality| worst.min(quality));
    assert!(worst > 0.2, "minimum scaled jacobian: {worst}");
    Ok(())
}

#[test]
fn buffer_snaps_to_surface() -> Result<(), AssertionError> {
    let target = watertight(tessellation());
    let mesh = core().buffer_hexes(&target, Fitting::Snap)?;
    let surface = target.mesh();
    let elements: Vec<&[usize]> = surface.connectivities().iter().flatten().collect();
    let bvh = target.bvh();
    let coordinates = mesh.coordinates();
    let deviation = (8..16)
        .map(|node| {
            let (point, _) = bvh
                .closest_point(&coordinates[node], surface.coordinates(), &elements)
                .unwrap();
            (&coordinates[node] - point).norm().value()
        })
        .fold(0.0, Scalar::max);
    assert!(deviation < 1.0e-12, "layer deviation: {deviation}");
    let worst = mesh
        .minimum_scaled_jacobians()
        .iter()
        .flatten()
        .fold(Scalar::INFINITY, |worst, &quality| worst.min(quality));
    assert!(worst > 0.2, "minimum scaled jacobian: {worst}");
    Ok(())
}

fn trimmed_tets(spacing: Scalar) -> (Watertight, Mesh<3>) {
    let tessellation = watertight(sphere(12, 16, 1.0));
    let (mut mesh, _) = tessellation
        .lattice_tet_background(Quantity::new(spacing))
        .unwrap();
    tessellation.trim(&mut mesh).unwrap();
    (tessellation, mesh)
}

fn deviation(mesh: &Mesh<3>, target: &Tessellation, first: usize) -> Scalar {
    let surface = target.mesh();
    let elements: Vec<&[usize]> = surface.connectivities().iter().flatten().collect();
    let bvh = target.bvh();
    let coordinates = mesh.coordinates();
    (first..mesh.number_of_nodes())
        .map(|node| {
            let (point, _) = bvh
                .closest_point(&coordinates[node], surface.coordinates(), &elements)
                .unwrap();
            (&coordinates[node] - point).norm().value()
        })
        .fold(0.0, Scalar::max)
}

fn worst_scaled_jacobian(mesh: &Mesh<3>) -> Scalar {
    mesh.minimum_scaled_jacobians()
        .iter()
        .flatten()
        .fold(Scalar::INFINITY, |worst, &quality| worst.min(quality))
}

#[test]
fn buffer_tets_raises_three_tetrahedra_per_boundary_triangle() {
    let (tessellation, trimmed) = trimmed_tets(0.3);
    let (elements, nodes) = (trimmed.number_of_elements(), trimmed.number_of_nodes());
    let faces = trimmed.exterior_faces().len();
    let boundary: FxHashSet<usize> = trimmed.exterior_faces().into_iter().flatten().collect();
    let mesh = trimmed.buffer_tets(&tessellation, Fitting::Soft).unwrap();
    assert_eq!(mesh.number_of_element_blocks(), 1);
    assert!(matches!(
        mesh.connectivities(),
        [Connectivity::Tetrahedral(_)]
    ));
    assert!(mesh.number_of_elements() > elements);
    assert_eq!(mesh.number_of_elements(), elements + 3 * faces);
    assert_eq!(mesh.number_of_nodes(), nodes + boundary.len());
    assert!(worst_scaled_jacobian(&mesh) > 0.0);
    let mut counts = FxHashMap::<[usize; 3], usize>::default();
    mesh.iter().flatten().for_each(|tet| {
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
            .iter()
            .for_each(|local| {
                let mut face = [tet[local[0]], tet[local[1]], tet[local[2]]];
                face.sort_unstable();
                *counts.entry(face).or_default() += 1
            })
    });
    assert!(counts.values().all(|&count| count <= 2));
    assert_eq!(counts.values().filter(|&&count| count == 1).count(), faces);
}

#[test]
fn buffer_tets_settles_its_layer_on_the_surface() {
    let (tessellation, trimmed) = trimmed_tets(0.3);
    let nodes = trimmed.number_of_nodes();
    let before = deviation(&trimmed, &tessellation, 0);
    let mesh = trimmed.buffer_tets(&tessellation, Fitting::Soft).unwrap();
    let after = deviation(&mesh, &tessellation, nodes);
    assert!(after < 0.25 * before, "{after} against {before}");
    assert!(worst_scaled_jacobian(&mesh) > 0.0);
}

#[test]
fn buffer_tets_snaps_its_layer_onto_the_surface() {
    let (tessellation, trimmed) = trimmed_tets(0.3);
    let nodes = trimmed.number_of_nodes();
    let mesh = trimmed.buffer_tets(&tessellation, Fitting::Snap).unwrap();
    assert!(
        deviation(&mesh, &tessellation, nodes) < 1.0e-12,
        "{}",
        deviation(&mesh, &tessellation, nodes)
    );
    assert!(worst_scaled_jacobian(&mesh) > 0.0);
}

#[test]
fn buffer_tets_rejects_a_hexahedral_mesh() {
    assert_eq!(
        core()
            .buffer_tets(&watertight(tessellation()), Fitting::Soft)
            .err(),
        Some("buffer_tets requires a single tetrahedral block")
    );
}

fn bar() -> Watertight {
    let min = [0.0, 0.0, 0.0];
    let max = [3.0, 0.3, 0.3];
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let coordinates = Coordinates::from(vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]);
    let quads: [[usize; 4]; 6] = [
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
        [0, 3, 2, 1],
        [4, 5, 6, 7],
    ];
    let faces: Vec<[usize; 3]> = quads
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect();
    watertight(Mesh::from((vec![Connectivity::Triangular(faces.into())], coordinates)).into())
}

fn assert_manifold_boundary(mesh: &Mesh<3>) {
    let mut edges: FxHashMap<[usize; 2], u32> = FxHashMap::default();
    for face in mesh.exterior_faces() {
        for i in 0..face.len() {
            let mut edge = [face[i], face[(i + 1) % face.len()]];
            edge.sort_unstable();
            *edges.entry(edge).or_insert(0) += 1;
        }
    }
    assert!(
        edges.values().all(|&count| count == 2),
        "non-manifold boundary: {:?}",
        edges.iter().filter(|&(_, &c)| c != 2).collect::<Vec<_>>()
    );
}

#[test]
fn buffer_tets_repairs_a_pinched_trim() -> Result<(), AssertionError> {
    let target = bar();
    let (mut mesh, _) = target.lattice_tet_background(Quantity::new(0.1))?;
    target.trim(&mut mesh)?;
    let mesh = mesh.buffer_tets(&target, Fitting::Soft)?;
    assert_eq!(mesh.number_of_element_blocks(), 1);
    assert_manifold_boundary(&mesh);
    assert!(worst_scaled_jacobian(&mesh) > 0.0);
    Ok(())
}

fn mirror_mismatch(mesh: &Mesh<3>, axis: usize) -> Scalar {
    let points: Vec<[Scalar; 3]> = mesh
        .coordinates()
        .iter()
        .map(|point| [point[0].value(), point[1].value(), point[2].value()])
        .collect();
    points
        .iter()
        .map(|point| {
            let mut mirrored = *point;
            mirrored[axis] = -mirrored[axis];
            points
                .iter()
                .map(|other| {
                    (0..3)
                        .map(|i| (other[i] - mirrored[i]).powi(2))
                        .sum::<Scalar>()
                        .sqrt()
                })
                .fold(Scalar::INFINITY, Scalar::min)
        })
        .fold(0.0, Scalar::max)
}

#[test]
fn buffer_preserves_mirror_symmetry() {
    let target = watertight(octahedron(2));
    let mut octree = Octree::<u16, usize>::from_features(
        &target,
        5.0,
        CurvatureSizing {
            tolerance: None,
            ..Default::default()
        },
        ROOT_MARGIN,
    )
    .unwrap();
    octree
        .equilibrate(Balancing::Weak(1), Pairing::Regular)
        .unwrap();
    let mut mesh = octree.dualize();
    target.trim(&mut mesh).unwrap();
    let mesh = mesh.buffer_hexes(&target, Fitting::Soft).unwrap();
    (0..3).for_each(|axis| {
        let mismatch = mirror_mismatch(&mesh, axis);
        assert!(mismatch < 1.0e-6, "axis {axis} mirror mismatch: {mismatch}");
    });
}

fn numberings() -> Vec<[usize; 6]> {
    fn extend(prefix: &mut Vec<usize>, all: &mut Vec<[usize; 6]>) {
        if prefix.len() == 6 {
            all.push(from_fn(|i| prefix[i]));
            return;
        }
        for node in 0..6 {
            if !prefix.contains(&node) {
                prefix.push(node);
                extend(prefix, all);
                prefix.pop();
            }
        }
    }
    let mut all = Vec::new();
    extend(&mut Vec::new(), &mut all);
    all
}

fn signed_volume(tet: [usize; 4], points: &[[f64; 3]; 6]) -> f64 {
    let [a, b, c, d] = tet.map(|node| points[node]);
    let [u, v, w]: [[f64; 3]; 3] = [b, c, d].map(|x| from_fn(|i| x[i] - a[i]));
    (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]))
        / 6.0
}

#[test]
fn a_prism_is_split_into_positive_tetrahedra_filling_it_whatever_its_numbering()
-> Result<(), AssertionError> {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    for numbering in numberings() {
        let mut points = [[0.0; 3]; 6];
        numbering
            .iter()
            .zip(corners)
            .for_each(|(&node, corner)| points[node] = corner);
        let base = [numbering[0], numbering[1], numbering[2]];
        let top = [numbering[3], numbering[4], numbering[5]];
        let tets = prism_tets(base, top);
        let volumes = tets.map(|tet| signed_volume(tet, &points));
        assert!(
            volumes.iter().all(|&volume| volume > 1.0e-12),
            "{numbering:?}"
        );
        Assert::within(1.0e-12).eq_within_tols(volumes.iter().sum::<f64>(), 0.5)?
    }
    Ok(())
}

#[test]
fn a_prism_cuts_each_lateral_quadrilateral_through_its_lowest_node() {
    for numbering in numberings() {
        let base = [numbering[0], numbering[1], numbering[2]];
        let top = [numbering[3], numbering[4], numbering[5]];
        let tets = prism_tets(base, top);
        let joined =
            |a: usize, b: usize| tets.iter().any(|tet| tet.contains(&a) && tet.contains(&b));
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let quadrilateral = [base[i], base[j], top[j], top[i]];
            let lowest = *quadrilateral.iter().min().unwrap();
            let at = quadrilateral
                .iter()
                .position(|&node| node == lowest)
                .unwrap();
            let opposite = quadrilateral[(at + 2) % 4];
            let other = [quadrilateral[(at + 1) % 4], quadrilateral[(at + 3) % 4]];
            assert!(joined(lowest, opposite), "{numbering:?}");
            assert!(!joined(other[0], other[1]), "{numbering:?}");
        }
    }
}

fn trimmed(target: &Watertight, spacing: Scalar) -> Mesh<3> {
    let (mut mesh, _) = target.lattice_background(Quantity::new(spacing)).unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn trimmed_dual(target: &Watertight, scale: Scalar) -> Mesh<3> {
    let (mut mesh, _) = target
        .dual_background(Balancing::Strong(1), scale, None, ROOT_MARGIN)
        .unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn trimmed_bar(target: &Watertight) -> Mesh<3> {
    let (mut mesh, _) = target.lattice_tet_background(Quantity::new(0.1)).unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn anchor(mesh: Mesh<3>) -> (usize, usize, Scalar, Scalar) {
    (
        mesh.number_of_elements(),
        mesh.number_of_nodes(),
        worst_scaled_jacobian(&mesh),
        mesh.volumes().iter().flatten().sum(),
    )
}

#[test]
fn the_buffers_give_the_recorded_counts_quality_and_volume() -> Result<(), AssertionError> {
    let ball = watertight(sphere(24, 48, 0.25));
    let ridge = oblique_ridge(40.0_f64.to_radians());
    let bar = bar();
    let cylinder = cylinder(1.5, 2.0, 32);
    let found = [
        anchor(trimmed_dual(&ball, 10.0).buffer_hexes(&ball, Fitting::Soft)?),
        anchor(trimmed(&ridge, 0.2).buffer_hexes(&ridge, Fitting::Snap)?),
        anchor(trimmed_bar(&bar).buffer_tets(&bar, Fitting::Soft)?),
        anchor(trimmed_bar(&bar).buffer_tets(&bar, Fitting::Snap)?),
        anchor(trimmed(&cylinder, 0.35).buffer_hexes_targeted(&cylinder, Fitting::Snap, 0.1)?),
    ];
    let recorded: [(usize, usize, Scalar, Scalar); 5] = [
        (1357, 1696, 0.5677, 0.06524),
        (573, 778, 0.0912, 2.9803),
        (3413, 774, 0.0955, 0.2716),
        (3413, 774, 0.0828, 0.2693),
        (499, 630, 0.1571, 13.9121),
    ];
    for ((elements, nodes, quality, volume), expected) in found.into_iter().zip(recorded) {
        assert_eq!((elements, nodes), (expected.0, expected.1));
        Assert::within(1.0e-3).eq_within_tols(quality, expected.2)?;
        Assert::within(1.0e-3).eq_within_tols(volume, expected.3)?;
    }
    Ok(())
}
