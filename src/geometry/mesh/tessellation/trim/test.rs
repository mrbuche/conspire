use crate::geometry::ntree::sizing::test::ROOT_MARGIN;
use crate::{
    geometry::{
        mesh::{
            Connectivity, Dualization, Fitting, Interfaces, Mesh, Verdict, Watertight,
            tessellation::D,
            test::{solid, sphere, watertight},
        },
        ntree::{Balance, Balancing, CurvatureSizing, Octree, Pairing},
    },
    math::{Quantity, Scalar},
};
use core::{array::from_fn, f64::consts::TAU};

fn worst_scaled_jacobian(mesh: &Mesh<D>) -> Scalar {
    mesh.minimum_scaled_jacobians()
        .into_iter()
        .flatten()
        .fold(Scalar::INFINITY, Scalar::min)
}

fn check_trimmed(background: usize, mesh: &Mesh<D>) {
    assert_eq!(mesh.number_of_element_blocks(), 1);
    assert!(matches!(
        mesh.connectivities(),
        [Connectivity::Tetrahedral(_)]
    ));
    assert!(mesh.number_of_elements() > 0);
    assert!(mesh.number_of_elements() < background);
    assert!(worst_scaled_jacobian(mesh) > 0.0);
}

#[test]
fn trims_an_octree_tet_background() {
    let tessellation = torus(1.0, 0.15, 64, 24);
    let (mut mesh, _) = tessellation
        .octree_tet_background(
            Balancing::Strong(1),
            Pairing::Regular,
            3.0,
            None,
            ROOT_MARGIN,
        )
        .unwrap();
    let background = mesh.number_of_elements();
    tessellation.trim(&mut mesh).unwrap();
    check_trimmed(background, &mesh);
}

#[test]
fn trims_a_lattice_tet_background() {
    let tessellation = torus(1.0, 0.15, 64, 24);
    let (mut mesh, _) = tessellation
        .lattice_tet_background(Quantity::new(0.1))
        .unwrap();
    let background = mesh.number_of_elements();
    tessellation.trim(&mut mesh).unwrap();
    check_trimmed(background, &mesh);
}

fn torus(major: Scalar, minor: Scalar, around: usize, tube: usize) -> Watertight {
    let mut coordinates = Vec::new();
    (0..around).for_each(|i| {
        let theta = TAU * i as Scalar / around as Scalar;
        (0..tube).for_each(|j| {
            let phi = TAU * j as Scalar / tube as Scalar;
            let radius = major + minor * phi.cos();
            coordinates.push([
                radius * theta.cos(),
                radius * theta.sin(),
                minor * phi.sin(),
            ])
        })
    });
    let index = |i: usize, j: usize| (i % around) * tube + (j % tube);
    let faces: Vec<[usize; D]> = (0..around)
        .flat_map(|i| {
            (0..tube).flat_map(move |j| {
                [
                    [index(i, j), index(i + 1, j), index(i + 1, j + 1)],
                    [index(i, j), index(i + 1, j + 1), index(i, j + 1)],
                ]
            })
        })
        .collect();
    watertight((faces, coordinates).into())
}

#[test]
fn dualized_slender_torus_is_not_inverted() {
    let tessellation = torus(1.0, 0.15, 64, 24);
    let mut octree = Octree::<u16, usize>::from_features(
        &tessellation,
        3.0,
        CurvatureSizing::default(),
        ROOT_MARGIN,
    )
    .unwrap();
    octree
        .equilibrate(Balancing::Strong(1), Pairing::Regular)
        .unwrap();
    let mut mesh = octree.dualize();
    let background = mesh.number_of_elements();
    tessellation.trim(&mut mesh).unwrap();
    assert!(mesh.number_of_elements() < background);
    let mesh = mesh.buffer_hexes(&tessellation, Fitting::Snap).unwrap();
    let worst = mesh
        .minimum_scaled_jacobians()
        .into_iter()
        .flatten()
        .fold(Scalar::INFINITY, Scalar::min);
    assert!(worst > 0.15, "{worst}");
}

#[test]
fn trim_keeps_the_same_cells_at_any_scale() {
    let trimmed = |scale: Scalar| {
        let tessellation = torus(scale, 0.15 * scale, 64, 24);
        let mut octree = Octree::<u16, usize>::from_features(
            &tessellation,
            3.0,
            CurvatureSizing::default(),
            ROOT_MARGIN,
        )
        .unwrap();
        octree
            .equilibrate(Balancing::Strong(1), Pairing::Regular)
            .unwrap();
        let mut mesh = octree.dualize();
        let background = mesh.number_of_elements();
        tessellation.trim(&mut mesh).unwrap();
        (background, mesh.number_of_elements())
    };
    let (background, kept) = trimmed(1.0);
    assert_eq!(trimmed(1.0e-4), (background, kept));
}

fn background(interfaces: &Interfaces, spacing: Scalar) -> Mesh<D> {
    interfaces
        .exterior()
        .unwrap()
        .lattice_background(Quantity::new(spacing))
        .unwrap()
        .0
}

fn cells(mesh: &Mesh<D>) -> Vec<Vec<[u64; D]>> {
    mesh.iter()
        .flatten()
        .map(|element| {
            element
                .iter()
                .map(|&node| from_fn(|i| mesh.coordinates()[node][i].value().to_bits()))
                .collect()
        })
        .collect()
}

#[test]
fn trimming_by_the_interfaces_of_one_solid_is_trimming_by_it_with_a_label() {
    let given = watertight(sphere(12, 16, 1.0));
    let interfaces = Interfaces::new(vec![watertight(sphere(12, 16, 1.0))]).unwrap();
    let mut expected = background(&interfaces, 0.3);
    let mut mesh = background(&interfaces, 0.3);
    given.trim(&mut expected).unwrap();
    interfaces.trim(&mut mesh).unwrap();
    assert_eq!(mesh.block_labels(), Some([0].as_slice()));
    assert_eq!(mesh.number_of_nodes(), expected.number_of_nodes());
    assert_eq!(cells(&mesh), cells(&expected));
}

fn two_solids() -> Interfaces {
    Interfaces::new(vec![
        solid([-0.5; 3], [0.5; 3]),
        watertight(sphere(24, 48, 0.55)),
    ])
    .unwrap()
}

#[test]
fn trimming_by_two_solids_keeps_every_cell_of_the_outside_and_gives_it_a_material() {
    let interfaces = two_solids();
    let mut outer = background(&interfaces, 0.08);
    let mut mesh = background(&interfaces, 0.08);
    interfaces.exterior().unwrap().trim(&mut outer).unwrap();
    interfaces.trim(&mut mesh).unwrap();
    assert_eq!(mesh.block_labels(), Some([0, 1].as_slice()));
    let sorted = |mesh: &Mesh<D>| {
        let mut cells = cells(mesh);
        cells.sort_unstable();
        cells
    };
    assert_eq!(sorted(&mesh), sorted(&outer));
    mesh.iter().enumerate().for_each(|(material, block)| {
        block.iter().for_each(|element| {
            let centroid: [Scalar; D] = from_fn(|axis| {
                element
                    .iter()
                    .map(|&node| mesh.coordinates()[node][axis].value())
                    .sum::<Scalar>()
                    / element.len() as Scalar
            });
            if let Some(owner) = interfaces.owner(&centroid.into()) {
                assert_eq!(material, owner);
            }
        })
    });
}

#[test]
fn a_cell_centred_outside_every_material_has_the_nearest() {
    let corners = |[x, y, z]: [Scalar; D]| {
        [
            [x, y, z],
            [x + 0.02, y, z],
            [x, y + 0.02, z],
            [x, y, z + 0.02],
        ]
    };
    let coordinates: Vec<[Scalar; D]> = [
        [0.57, 0.0, 0.0],
        [0.53, 0.45, 0.45],
        [0.0, 0.0, 0.0],
        [0.45, 0.45, 0.45],
    ]
    .into_iter()
    .flat_map(corners)
    .collect();
    let tets: Vec<[usize; 4]> = (0..4)
        .map(|tet| from_fn(|corner| 4 * tet + corner))
        .collect();
    let mesh = Mesh::from((
        vec![Connectivity::Tetrahedral(tets.into())],
        coordinates.into(),
    ));
    assert_eq!(two_solids().owners_of(&mesh), [1, 0, 1, 0]);
}

#[test]
fn trimming_by_the_interfaces_needs_a_single_block() {
    let interfaces = Interfaces::new(vec![watertight(sphere(12, 16, 1.0))]).unwrap();
    let mut mesh = background(&interfaces, 0.3);
    interfaces.trim(&mut mesh).unwrap();
    interfaces.trim(&mut mesh).unwrap();
    let mut surface = Mesh::from((
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0; D]; D].into(),
    ));
    assert_eq!(
        interfaces.trim(&mut surface),
        Err("only a single block of hexahedra or tetrahedra can be trimmed")
    );
}
