use super::{super::test::lattice, PeeledSheets};
use crate::{
    geometry::{
        Coordinates,
        mesh::{
            Connectivities, Connectivity, Fitting, Mesh, Tessellation, Verdict, Watertight,
            test::{solid, sphere, watertight},
        },
    },
    math::{FxHashMap, Quantity},
};
use core::array::from_fn;

const N: usize = 6;

fn nested(label: [usize; 3]) -> usize {
    label.iter().all(|index| (2..4).contains(index)).into()
}

fn triple_line(label: [usize; 3]) -> usize {
    let [i, j, k] = label;
    if (2..4).contains(&i) && (2..4).contains(&j) && (1..5).contains(&k) {
        i - 1
    } else {
        0
    }
}

fn face_counts(mesh: &Mesh<3>) -> FxHashMap<[usize; 4], usize> {
    let mut counts = FxHashMap::default();
    for block in mesh.iter() {
        for element in block.iter() {
            for face in block.element_faces(element) {
                let mut key: [usize; 4] = from_fn(|node| face[node]);
                key.sort_unstable();
                *counts.entry(key).or_default() += 1;
            }
        }
    }
    counts
}

fn volume(mesh: &Mesh<3>) -> f64 {
    mesh.volumes().iter().flatten().sum()
}

const LAYERS: [usize; 3] = [1, 2, 3];

fn open(peeled: &mut PeeledSheets, layers: usize, per: usize) {
    let faces = peeled.sheets[0].1.len();
    let mut factors: FxHashMap<usize, f64> = peeled.sheets[0]
        .1
        .iter()
        .flatten()
        .map(|&node| (node, 1.1))
        .collect();
    [(0, 1.0, false), (1, -1.0, true)]
        .into_iter()
        .for_each(|(block, direction, inward)| {
            let all: Vec<Vec<usize>> = peeled.mesh.connectivities()[block]
                .iter()
                .map(|element| element.to_vec())
                .collect();
            all[all.len() - faces * layers * per..]
                .chunks(layers * per)
                .for_each(|face| {
                    let mut levels: Vec<_> = face.chunks(per).collect();
                    if inward {
                        levels.reverse()
                    }
                    levels.into_iter().enumerate().for_each(|(level, cells)| {
                        let factor = 1.1 + direction * 0.1 * (level + 1) as f64 / layers as f64;
                        cells.iter().flatten().for_each(|&node| {
                            factors.entry(node).or_insert(factor);
                        })
                    })
                })
        });
    factors.into_iter().for_each(|(node, factor)| {
        let point = &peeled.mesh.coordinates[node];
        let moved = from_fn(|axis| 3.0 + (point[axis].value() - 3.0) * factor);
        peeled.mesh.coordinates[node] = moved.into();
    });
}

fn positive_layers(peeled: &PeeledSheets, layers: usize, per: usize) -> bool {
    let count = peeled.sheets[0].1.len() * layers * per;
    peeled.mesh.volumes().iter().all(|block| {
        block
            .iter()
            .rev()
            .take(count)
            .all(|&volume| volume > 1.0e-6)
    })
}

#[test]
fn a_core_is_peeled_into_layers_on_each_side_of_its_surface_and_stays_conforming() {
    LAYERS.into_iter().for_each(|layers| {
        let mesh = lattice([N; 3], nested);
        let nodes = mesh.number_of_nodes();
        let before = volume(&mesh);
        let peeled = mesh.peel(layers, &[]).unwrap();
        assert_eq!(peeled.sheets.len(), 1);
        assert_eq!(peeled.sheets[0].0, (1, Some(0)));
        assert_eq!(peeled.sheets[0].1.len(), 24);
        assert_eq!(peeled.mesh.block_labels(), Some(&[0, 1][..]));
        assert_eq!(peeled.mesh.number_of_elements(), N.pow(3) + 2 * layers * 24);
        assert_eq!(peeled.mesh.number_of_nodes(), nodes + 2 * layers * 26);
        assert_eq!(
            peeled.free.len(),
            nodes + 2 * layers * 26 - ((N + 1).pow(3) - (N - 1).pow(3))
        );
        let counts = face_counts(&peeled.mesh);
        assert!(counts.values().all(|&count| count <= 2));
        assert_eq!(
            counts.values().filter(|&&count| count == 1).count(),
            6 * N * N
        );
        assert!((volume(&peeled.mesh) - before).abs() < 1.0e-12);
    })
}

#[test]
fn the_layers_open_into_positive_volumes_when_the_sheet_is_moved_out_of_the_core() {
    LAYERS.into_iter().for_each(|layers| {
        let mut peeled = lattice([N; 3], nested).peel(layers, &[]).unwrap();
        open(&mut peeled, layers, 1);
        assert!(positive_layers(&peeled, layers, 1), "{layers} layers");
    })
}

#[test]
fn three_blocks_meeting_along_a_line_stay_closed_and_conforming_after_the_peel() {
    LAYERS.into_iter().for_each(|layers| {
        let mesh = lattice([N; 3], triple_line);
        let before = volume(&mesh);
        let peeled = mesh.peel(layers, &[]).unwrap();
        let pairs: Vec<(usize, Option<usize>)> =
            peeled.sheets.iter().map(|&(pair, _)| pair).collect();
        assert_eq!(pairs, [(1, Some(0)), (2, Some(0)), (2, Some(1))]);
        let faces: usize = peeled.sheets.iter().map(|(_, faces)| faces.len()).sum();
        assert_eq!(
            peeled.mesh.number_of_elements(),
            N.pow(3) + 2 * layers * faces
        );
        let counts = face_counts(&peeled.mesh);
        assert!(counts.values().all(|&count| count <= 2));
        assert_eq!(
            counts.values().filter(|&&count| count == 1).count(),
            6 * N * N
        );
        assert!((volume(&peeled.mesh) - before).abs() < 1.0e-12);
    })
}

#[test]
fn a_sheet_that_reaches_the_boundary_is_refused() {
    assert!(lattice([2, 1, 1], |[i, ..]| i).peel(1, &[]).is_err());
}

#[test]
fn no_layers_are_refused() {
    assert!(lattice([N; 3], nested).peel(0, &[]).is_err());
}

#[test]
fn blocks_without_labels_are_refused() {
    let unlabeled = Mesh::from((
        vec![Connectivity::Hexahedral(
            vec![[0, 1, 2, 3, 4, 5, 6, 7]].into(),
        )],
        vec![[0.0; 3]; 8].into(),
    ));
    assert!(unlabeled.peel(1, &[]).is_err());
}

fn tet_lattice(nel: [usize; 3], labels: impl Fn([usize; 3]) -> usize) -> Mesh<3> {
    let cells = (0..nel[2])
        .flat_map(|k| (0..nel[1]).flat_map(move |j| (0..nel[0]).map(move |i| [i, j, k])));
    Mesh::from_lattice_tets(
        cells.map(|cell| (cell, labels(cell))),
        nel,
        &[1.0; 3].into(),
        &[0.0; 3].into(),
    )
}

fn tet_face_counts(mesh: &Mesh<3>) -> FxHashMap<[usize; 3], usize> {
    let mut counts = FxHashMap::default();
    for block in mesh.iter() {
        for element in block.iter() {
            for face in block.element_faces(element) {
                let mut key: [usize; 3] = from_fn(|node| face[node]);
                key.sort_unstable();
                *counts.entry(key).or_default() += 1;
            }
        }
    }
    counts
}

#[test]
fn a_tetrahedral_core_is_peeled_into_layers_on_each_side_of_its_surface_and_stays_conforming() {
    LAYERS.into_iter().for_each(|layers| {
        let mesh = tet_lattice([N; 3], nested);
        let nodes = mesh.number_of_nodes();
        let before = volume(&mesh);
        let peeled = mesh.peel(layers, &[]).unwrap();
        let triangles = 2 * 24;
        assert_eq!(peeled.sheets.len(), 1);
        assert_eq!(peeled.sheets[0].0, (1, Some(0)));
        assert_eq!(peeled.sheets[0].1.len(), triangles);
        assert_eq!(peeled.mesh.block_labels(), Some(&[0, 1][..]));
        assert_eq!(
            peeled.mesh.number_of_elements(),
            6 * N.pow(3) + 2 * layers * 3 * triangles
        );
        assert_eq!(peeled.mesh.number_of_nodes(), nodes + 2 * layers * 26);
        assert_eq!(
            peeled.free.len(),
            nodes + 2 * layers * 26 - ((N + 1).pow(3) - (N - 1).pow(3))
        );
        let counts = tet_face_counts(&peeled.mesh);
        assert!(counts.values().all(|&count| count <= 2));
        assert_eq!(
            counts.values().filter(|&&count| count == 1).count(),
            12 * N * N
        );
        assert!((volume(&peeled.mesh) - before).abs() < 1.0e-12);
    })
}

#[test]
fn the_tetrahedral_layers_open_into_positive_volumes_when_the_sheet_is_moved_out_of_the_core() {
    LAYERS.into_iter().for_each(|layers| {
        let mut peeled = tet_lattice([N; 3], nested).peel(layers, &[]).unwrap();
        open(&mut peeled, layers, 3);
        assert!(positive_layers(&peeled, layers, 3), "{layers} layers");
    })
}

#[test]
fn three_tetrahedral_blocks_meeting_along_a_line_stay_closed_and_conforming_after_the_peel() {
    LAYERS.into_iter().for_each(|layers| {
        let mesh = tet_lattice([N; 3], triple_line);
        let before = volume(&mesh);
        let peeled = mesh.peel(layers, &[]).unwrap();
        let pairs: Vec<(usize, Option<usize>)> =
            peeled.sheets.iter().map(|&(pair, _)| pair).collect();
        assert_eq!(pairs, [(1, Some(0)), (2, Some(0)), (2, Some(1))]);
        let faces: usize = peeled.sheets.iter().map(|(_, faces)| faces.len()).sum();
        assert_eq!(
            peeled.mesh.number_of_elements(),
            6 * N.pow(3) + 6 * layers * faces
        );
        let counts = tet_face_counts(&peeled.mesh);
        assert!(counts.values().all(|&count| count <= 2));
        assert_eq!(
            counts.values().filter(|&&count| count == 1).count(),
            12 * N * N
        );
        assert!((volume(&peeled.mesh) - before).abs() < 1.0e-12);
    })
}

#[test]
fn a_tetrahedral_sheet_that_reaches_the_boundary_is_refused() {
    assert!(tet_lattice([2, 1, 1], |[i, ..]| i).peel(1, &[]).is_err());
}

#[test]
fn blocks_of_different_kinds_are_refused() {
    let tets = tet_lattice([N; 3], nested);
    let hexes = lattice([N; 3], nested);
    let (tet_blocks, coordinates): (_, Coordinates<3>) = tets.into();
    let (hex_blocks, _) = hexes.into();
    let mut blocks = tet_blocks.into_blocks();
    blocks.truncate(1);
    blocks.push(hex_blocks.into_blocks().remove(1));
    let mixed: Mesh<3> = (Connectivities::from((blocks, vec![0, 1])), coordinates).into();
    assert!(mixed.peel(1, &[]).is_err());
}

#[test]
fn an_exposed_boundary_gets_layers_inside_its_blocks_and_stays_conforming() {
    LAYERS.into_iter().for_each(|layers| {
        let mesh = lattice([2, 1, 1], |[i, ..]| i);
        let before = volume(&mesh);
        let peeled = mesh.peel(layers, &[0, 1]).unwrap();
        let pairs: Vec<(usize, Option<usize>)> =
            peeled.sheets.iter().map(|&(pair, _)| pair).collect();
        assert_eq!(pairs, [(0, None), (1, None), (1, Some(0))]);
        assert_eq!(peeled.mesh.number_of_elements(), 2 + layers * (5 + 5 + 2));
        assert_eq!(peeled.free.len(), peeled.mesh.number_of_nodes());
        let counts = face_counts(&peeled.mesh);
        assert!(counts.values().all(|&count| count <= 2));
        assert_eq!(counts.values().filter(|&&count| count == 1).count(), 10);
        assert!((volume(&peeled.mesh) - before).abs() < 1.0e-12);
    })
}

#[test]
fn an_interface_reaching_a_boundary_that_is_not_exposed_is_refused() {
    assert!(lattice([2, 1, 1], |[i, ..]| i).peel(1, &[1]).is_err());
}

#[test]
fn an_exposed_boundary_that_is_not_a_manifold_is_refused() {
    let mesh = Mesh::<3>::from_lattice_cells(
        [([0, 0, 0], 0), ([1, 1, 0], 0)],
        [2, 2, 1],
        &[1.0; 3].into(),
        &[0.0; 3].into(),
    );
    assert_eq!(
        mesh.peel(1, &[0]).err(),
        Some("the exposed boundary is not a manifold")
    );
}

fn labeled(mesh: Mesh<3>) -> Mesh<3> {
    let (blocks, coordinates) = mesh.into();
    (
        Connectivities::from((blocks.into_blocks(), vec![0])),
        coordinates,
    )
        .into()
}

fn assert_peel_is_the_buffer(
    target: &Watertight,
    background: impl Fn() -> Mesh<3>,
    buffer: fn(Mesh<3>, &Watertight, Fitting) -> Result<Mesh<3>, &'static str>,
) {
    [Fitting::Soft, Fitting::Snap]
        .into_iter()
        .for_each(|fitting| {
            let expected = buffer(background(), target, fitting).unwrap();
            let nodes = background().number_of_nodes();
            let PeeledSheets {
                mut mesh,
                sheets,
                free,
                boundary,
            } = labeled(background()).peel(1, &[0]).unwrap();
            assert_eq!(sheets.len(), 1);
            assert_eq!(boundary, mesh.number_of_nodes() - nodes);
            let layer = &free[..boundary];
            mesh.fit_to(&free, layer, target, &[], fitting).unwrap();
            let elements = |mesh: &Mesh<3>| -> Vec<Vec<usize>> {
                mesh.iter()
                    .flatten()
                    .map(|element| element.to_vec())
                    .collect()
            };
            let points = |mesh: &Mesh<3>| -> Vec<[u64; 3]> {
                mesh.coordinates()
                    .into_iter()
                    .map(|point| from_fn(|axis| point[axis].value().to_bits()))
                    .collect()
            };
            assert_eq!(mesh.number_of_element_blocks(), 1);
            assert_eq!(elements(&mesh), elements(&expected));
            assert_eq!(points(&mesh), points(&expected));
        })
}

#[test]
fn the_outer_layer_of_one_block_of_hexahedra_is_the_buffer() {
    let target = watertight(sphere(12, 16, 1.0));
    let background = || {
        let (mut mesh, _) = target.lattice_background(Quantity::new(0.35)).unwrap();
        target.trim(&mut mesh).unwrap();
        mesh.restrict().unwrap();
        mesh
    };
    assert_peel_is_the_buffer(&target, background, Mesh::buffer_hexes);
}

#[test]
fn the_outer_layer_of_one_block_of_tetrahedra_is_the_buffer() {
    let target = watertight(sphere(12, 16, 1.0));
    let background = || {
        let (mut mesh, _) = target.lattice_tet_background(Quantity::new(0.35)).unwrap();
        target.trim(&mut mesh).unwrap();
        mesh
    };
    assert_peel_is_the_buffer(&target, background, Mesh::buffer_tets);
}

fn fitted_halves(interface: bool, fitting: Fitting) -> (f64, f64) {
    let target = solid([-0.2; 3], [4.2; 3]);
    let between: Tessellation = (
        vec![[0, 1, 2], [0, 2, 3]],
        vec![
            [2.4, -1.0, -1.0],
            [2.4, 5.0, -1.0],
            [2.4, 5.0, 5.0],
            [2.4, -1.0, 5.0],
        ],
    )
        .into();
    let PeeledSheets {
        mut mesh,
        mut sheets,
        free,
        ..
    } = lattice([4; 3], |[i, ..]| usize::from(i > 1))
        .peel(1, &[0, 1])
        .unwrap();
    let (pair, faces) = sheets.pop().unwrap();
    assert_eq!(pair, (1, Some(0)));
    let mut boundary: Vec<usize> = mesh.exterior_faces().into_iter().flatten().collect();
    boundary.sort_unstable();
    boundary.dedup();
    let mut inner: Vec<usize> = faces
        .iter()
        .flatten()
        .copied()
        .filter(|node| boundary.binary_search(node).is_err())
        .collect();
    inner.sort_unstable();
    inner.dedup();
    let interfaces = [(&between, faces)];
    let interfaces = &interfaces[..usize::from(interface)];
    mesh.fit_to(&free, &boundary, &target, interfaces, fitting)
        .unwrap();
    let off = boundary
        .iter()
        .map(|&node| {
            let point = &mesh.coordinates()[node];
            (0..3)
                .map(|axis| (point[axis].value() - 2.0).abs())
                .fold(0.0, f64::max)
                - 2.2
        })
        .fold(0.0, |off: f64, away| off.max(away.abs()));
    let position = inner
        .iter()
        .map(|&node| mesh.coordinates()[node][0].value())
        .sum::<f64>()
        / inner.len() as f64;
    (off, position)
}

#[test]
fn the_outer_surface_and_the_surfaces_within_are_each_fitted_to_their_own() {
    [Fitting::Soft, Fitting::Snap]
        .into_iter()
        .for_each(|fitting| {
            let (off, with) = fitted_halves(true, fitting);
            let (_, without) = fitted_halves(false, fitting);
            assert!((with - 2.4).abs() < 0.05, "{fitting:?}: {with}");
            assert!((without - 2.0).abs() < 0.05, "{fitting:?}: {without}");
            if let Fitting::Snap = fitting {
                assert!(off < 1.0e-9, "{off}");
            }
        })
}
