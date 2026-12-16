use crate::geometry::ntree::sizing::test::{CUT_MARGIN, ROOT_MARGIN};
use crate::{
    geometry::{
        Coordinate,
        mesh::{
            Connectivity, Fitting, Interfaces, Mesh, Tessellation, Verdict, Watertight,
            test::{solid, sphere, watertight},
        },
        ntree::{Balancing, Pairing},
        solid::Partition,
    },
    math::{FxHashSet, Quantity, Tensor},
};
use core::{array::from_fn, f64::consts::PI};

const CENTERS: [[f64; 3]; 2] = [[-0.12, 0.011, 0.007], [0.16, -0.009, 0.013]];
const RADII: [f64; 2] = [0.22, 0.2];

fn ball(center: [f64; 3], tessellation: Tessellation) -> Watertight {
    let surface = tessellation.mesh();
    let points: Vec<Coordinate<3>> = surface
        .coordinates()
        .iter()
        .map(|point| from_fn(|axis| point[axis].value() + center[axis]).into())
        .collect();
    let faces: Vec<[usize; 3]> = surface
        .connectivities()
        .iter()
        .flatten()
        .map(|nodes| [nodes[0], nodes[1], nodes[2]])
        .collect();
    Watertight::new((faces, points).into()).unwrap()
}

fn box_with_one_ball() -> Vec<Watertight> {
    vec![
        solid([-0.5; 3], [0.5; 3]),
        ball([0.0; 3], sphere(24, 48, 0.25)),
    ]
}

fn box_with_two_balls() -> Vec<Watertight> {
    vec![
        solid([-0.5; 3], [0.5; 3]),
        ball(CENTERS[0], sphere(40, 80, RADII[0])),
        ball(CENTERS[1], sphere(41, 83, RADII[1])),
    ]
}

fn conformed(solids: fn() -> Vec<Watertight>, n: usize) -> (Mesh<3>, Vec<usize>) {
    let mut mesh = Mesh::from_partition(
        &Partition::new(solids()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [n; 3],
    )
    .unwrap();
    let originals = mesh.iter().map(Connectivity::number_of_elements).collect();
    mesh.conform(&Interfaces::new(solids()).unwrap(), Fitting::Soft)
        .unwrap();
    (mesh, originals)
}

fn dual_ball(scale: f64) -> Mesh<3> {
    let (background, _) = watertight(sphere(24, 48, 0.25))
        .dual_background(Balancing::Strong(1), scale, None, CUT_MARGIN)
        .unwrap();
    background
        .label_by_partition(&Partition::new(box_with_one_ball()))
        .unwrap()
}

fn conformed_dual(scale: f64) -> (Mesh<3>, Vec<usize>) {
    let mut mesh = dual_ball(scale);
    let originals = mesh.iter().map(Connectivity::number_of_elements).collect();
    mesh.conform(
        &Interfaces::new(box_with_one_ball()).unwrap(),
        Fitting::Soft,
    )
    .unwrap();
    (mesh, originals)
}

fn sheet_quality(mesh: &Mesh<3>, originals: &[usize]) -> f64 {
    let layers: FxHashSet<usize> = mesh
        .iter()
        .zip(originals)
        .flat_map(|(block, &count)| block.iter().skip(count).flatten().copied())
        .collect();
    mesh.minimum_scaled_jacobians()
        .iter()
        .zip(mesh.iter())
        .flat_map(|(qualities, block)| {
            qualities
                .iter()
                .zip(block.iter())
                .filter(|(_, element)| element.iter().any(|node| layers.contains(node)))
                .map(|(&quality, _)| quality)
                .collect::<Vec<_>>()
        })
        .fold(f64::INFINITY, f64::min)
}

fn least_quality(mesh: &Mesh<3>) -> f64 {
    mesh.minimum_scaled_jacobians()
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

fn volumes(mesh: &Mesh<3>) -> Vec<f64> {
    mesh.volumes()
        .iter()
        .map(|block| block.iter().sum())
        .collect()
}

fn ball_volume(radius: f64) -> f64 {
    4.0 / 3.0 * PI * radius.powi(3)
}

#[test]
fn a_ball_in_a_box_is_conformed_without_losing_quality_or_volume() {
    let (mesh, originals) = conformed(box_with_one_ball, 12);
    assert_eq!(mesh.block_labels(), Some(&[0, 1][..]));
    assert!(least_quality(&mesh) > 0.3);
    assert!(sheet_quality(&mesh, &originals) > 0.35);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[1] / ball_volume(0.25) - 1.0).abs() < 0.02);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn two_overlapping_balls_in_a_box_are_conformed_along_the_triple_line() {
    let (mesh, _) = conformed(box_with_two_balls, 24);
    assert_eq!(mesh.block_labels(), Some(&[0, 1, 2][..]));
    assert!(least_quality(&mesh) > 0.05);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[2] / ball_volume(RADII[1]) - 1.0).abs() < 0.02);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn a_ball_on_a_graded_dual_mesh_is_conformed_as_well_as_on_a_uniform_one() {
    let (mesh, originals) = conformed_dual(10.0);
    assert_eq!(mesh.block_labels(), Some(&[0, 1][..]));
    assert!(sheet_quality(&mesh, &originals) > 0.35);
    assert!(least_quality(&mesh) > 0.25);
    assert!((volumes(&mesh)[1] / ball_volume(0.25) - 1.0).abs() < 0.02);
}

#[test]
fn a_material_without_a_surface_between_it_and_its_neighbor_is_refused() {
    let mut mesh = Mesh::from_partition(
        &Partition::new(box_with_one_ball()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [12; 3],
    )
    .unwrap();
    let interfaces = Interfaces::new(box_with_one_ball().into_iter().take(1).collect()).unwrap();
    assert!(mesh.conform(&interfaces, Fitting::Soft).is_err());
}

fn layered(mut mesh: Mesh<3>, solids: fn() -> Vec<Watertight>) -> Mesh<3> {
    mesh.conform_layers(&Interfaces::new(solids()).unwrap(), Fitting::Soft, 3)
        .unwrap();
    mesh
}

fn partitioned(solids: fn() -> Vec<Watertight>, n: usize) -> Mesh<3> {
    Mesh::from_partition(
        &Partition::new(solids()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [n; 3],
    )
    .unwrap()
}

#[test]
#[cfg_attr(coverage, ignore)]
fn three_layers_on_each_side_of_a_ball_open_without_losing_quality_or_volume() {
    let mesh = layered(partitioned(box_with_one_ball, 12), box_with_one_ball);
    assert_eq!(
        mesh.number_of_elements(),
        12_usize.pow(3) + 3 * (2 * 192 + 6 * 12 * 12)
    );
    assert!(least_quality(&mesh) > 0.2);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[1] / ball_volume(0.25) - 1.0).abs() < 0.02);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn three_layers_open_along_the_triple_line_of_two_overlapping_balls() {
    let mesh = layered(partitioned(box_with_two_balls, 24), box_with_two_balls);
    assert!(least_quality(&mesh) > 0.05);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[2] / ball_volume(RADII[1]) - 1.0).abs() < 0.02);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn three_layers_open_on_a_graded_dual_mesh() {
    let mesh = layered(dual_ball(10.0), box_with_one_ball);
    assert!(least_quality(&mesh) > 0.2);
    assert!((volumes(&mesh)[1] / ball_volume(0.25) - 1.0).abs() < 0.02);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn three_layers_of_tetrahedra_open_without_losing_volume() {
    let mesh = Mesh::from_partition_tets(
        &Partition::new(box_with_one_ball()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [12; 3],
    )
    .unwrap();
    let mesh = layered(mesh, box_with_one_ball);
    assert!(least_quality(&mesh) > 0.09);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[1] / ball_volume(0.25) - 1.0).abs() < 0.02);
}

#[test]
fn conforming_with_no_layers_is_refused() {
    let mut mesh = partitioned(box_with_one_ball, 12);
    let interfaces = Interfaces::new(box_with_one_ball()).unwrap();
    assert!(mesh.conform_layers(&interfaces, Fitting::Soft, 0).is_err());
}

fn conformed_tets(solids: fn() -> Vec<Watertight>, n: usize) -> (Mesh<3>, Vec<usize>) {
    let mut mesh = Mesh::from_partition_tets(
        &Partition::new(solids()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [n; 3],
    )
    .unwrap();
    let originals = mesh.iter().map(Connectivity::number_of_elements).collect();
    mesh.conform(&Interfaces::new(solids()).unwrap(), Fitting::Soft)
        .unwrap();
    (mesh, originals)
}

#[test]
fn a_ball_in_a_box_of_tetrahedra_is_conformed_without_losing_quality_or_volume() {
    let (mesh, originals) = conformed_tets(box_with_one_ball, 6);
    assert_eq!(mesh.block_labels(), Some(&[0, 1][..]));
    assert!(least_quality(&mesh) > 0.1);
    assert!(sheet_quality(&mesh, &originals) > 0.1);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[1] / ball_volume(0.25) - 1.0).abs() < 0.05);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn two_overlapping_balls_in_a_box_of_tetrahedra_are_conformed_along_the_triple_line() {
    let (mesh, _) = conformed_tets(box_with_two_balls, 12);
    assert_eq!(mesh.block_labels(), Some(&[0, 1, 2][..]));
    assert!(least_quality(&mesh) > 0.03);
    let volumes = volumes(&mesh);
    assert!((volumes.iter().sum::<f64>() - 1.0).abs() < 1.0e-3);
    assert!((volumes[2] / ball_volume(RADII[1]) - 1.0).abs() < 0.03);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn a_ball_on_a_graded_tetrahedral_mesh_is_conformed_as_well_as_on_a_uniform_one() {
    let (background, _) = Interfaces::new(box_with_one_ball())
        .unwrap()
        .octree_tet_background(
            Balancing::Strong(1),
            Pairing::Regular,
            &[4.0; 2],
            None,
            ROOT_MARGIN,
        )
        .unwrap();
    let mut mesh = background
        .label_by_partition(&Partition::new(box_with_one_ball()))
        .unwrap();
    let originals: Vec<usize> = mesh.iter().map(Connectivity::number_of_elements).collect();
    mesh.conform(
        &Interfaces::new(box_with_one_ball()).unwrap(),
        Fitting::Soft,
    )
    .unwrap();
    assert_eq!(mesh.block_labels(), Some(&[0, 1][..]));
    assert!(least_quality(&mesh) > 0.1);
    assert!(sheet_quality(&mesh, &originals) > 0.1);
    assert!((volumes(&mesh)[1] / ball_volume(0.25) - 1.0).abs() < 0.03);
}

#[test]
fn a_tetrahedral_material_without_a_surface_between_it_and_its_neighbor_is_refused() {
    let mut mesh = Mesh::from_partition_tets(
        &Partition::new(box_with_one_ball()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [6; 3],
    )
    .unwrap();
    let interfaces = Interfaces::new(box_with_one_ball().into_iter().take(1).collect()).unwrap();
    assert!(mesh.conform(&interfaces, Fitting::Soft).is_err());
}

fn trimmed(target: &Watertight, tetrahedra: bool, spacing: f64) -> Mesh<3> {
    let (mut mesh, _) = if tetrahedra {
        target.lattice_tet_background(Quantity::new(spacing))
    } else {
        target.lattice_background(Quantity::new(spacing))
    }
    .unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn points(mesh: &Mesh<3>) -> Vec<[u64; 3]> {
    mesh.coordinates()
        .into_iter()
        .map(|point| from_fn(|axis| point[axis].value().to_bits()))
        .collect()
}

fn elements(mesh: &Mesh<3>) -> Vec<Vec<usize>> {
    mesh.iter()
        .flatten()
        .map(|element| element.to_vec())
        .collect()
}

#[test]
#[cfg_attr(coverage, ignore)]
fn conforming_to_one_material_is_the_buffer() {
    let given = watertight(sphere(12, 16, 1.0));
    let interfaces = Interfaces::new(vec![watertight(sphere(12, 16, 1.0))]).unwrap();
    [false, true].into_iter().for_each(|tetrahedra| {
        [Fitting::Soft, Fitting::Snap]
            .into_iter()
            .for_each(|fitting| {
                let background = trimmed(&given, tetrahedra, 0.35);
                let expected = if tetrahedra {
                    background.buffer_tets(&given, fitting)
                } else {
                    background.buffer_hexes(&given, fitting)
                }
                .unwrap();
                let (mut mesh, _) = if tetrahedra {
                    given.lattice_tet_background(Quantity::new(0.35))
                } else {
                    given.lattice_background(Quantity::new(0.35))
                }
                .unwrap();
                interfaces.trim(&mut mesh).unwrap();
                mesh.conform(&interfaces, fitting).unwrap();
                assert_eq!(mesh.block_labels(), Some(&[0][..]));
                assert_eq!(elements(&mesh), elements(&expected));
                assert_eq!(points(&mesh), points(&expected));
            })
    })
}

fn ball_through_a_box() -> Vec<Watertight> {
    vec![
        solid([-0.5; 3], [0.5; 3]),
        ball([0.47, 0.011, 0.007], sphere(24, 48, 0.3)),
    ]
}

#[test]
#[cfg_attr(coverage, ignore)]
fn a_trimmed_background_is_conformed_inside_and_out() {
    let interfaces = Interfaces::new(ball_through_a_box()).unwrap();
    let exterior = interfaces.exterior().unwrap();
    let volume = exterior.enclosed_volume().value();
    [false, true].into_iter().for_each(|tetrahedra| {
        [Fitting::Soft, Fitting::Snap]
            .into_iter()
            .for_each(|fitting| {
                let (mut mesh, _) = if tetrahedra {
                    exterior.lattice_tet_background(Quantity::new(0.08))
                } else {
                    exterior.lattice_background(Quantity::new(0.08))
                }
                .unwrap();
                interfaces.trim(&mut mesh).unwrap();
                mesh.conform(&interfaces, fitting).unwrap();
                let total: f64 = volumes(&mesh).iter().sum();
                let quality = least_quality(&mesh);
                assert_eq!(mesh.block_labels(), Some(&[0, 1][..]));
                match fitting {
                    Fitting::Soft => assert!(quality > 0.05, "{tetrahedra}: {quality}"),
                    Fitting::Snap => assert!(quality > -1.0e-6, "{tetrahedra}: {quality}"),
                }
                assert!(
                    (total / volume - 1.0).abs() < 0.02,
                    "{tetrahedra} {fitting:?}: {total} {volume}"
                );
            })
    })
}

fn lone_ball() -> Vec<Watertight> {
    vec![ball([0.0; 3], sphere(24, 48, 0.25))]
}

fn lone_balls() -> Vec<Watertight> {
    box_with_two_balls().split_off(1)
}

#[test]
fn a_staircase_around_a_ball_is_conformed_to_its_surface_with_layers_inside_it() {
    let mesh = layered(partitioned(lone_ball, 12), lone_ball);
    assert!(least_quality(&mesh) > 0.6);
    assert!((volumes(&mesh)[0] / ball_volume(0.25) - 1.0).abs() < 0.01);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn the_interface_of_two_overlapping_balls_is_conformed_where_it_meets_the_outside() {
    let mesh = layered(partitioned(lone_balls, 24), lone_balls);
    assert!(least_quality(&mesh) > 0.05);
    assert!((volumes(&mesh)[1] / ball_volume(RADII[1]) - 1.0).abs() < 0.01);
}

#[test]
#[cfg_attr(coverage, ignore)]
fn a_staircase_of_tetrahedra_around_a_ball_is_conformed_to_its_surface() {
    let mesh = Mesh::from_partition_tets(
        &Partition::new(lone_ball()),
        &Coordinate::from([-0.5; 3]),
        &Coordinate::from([0.5; 3]),
        [12; 3],
    )
    .unwrap();
    let mesh = layered(mesh, lone_ball);
    assert!(least_quality(&mesh) > 0.15);
    assert!((volumes(&mesh)[0] / ball_volume(0.25) - 1.0).abs() < 0.01);
}
