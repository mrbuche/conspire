use super::super::adjacency::Tetrahedra;
use crate::geometry::{
    Coordinates,
    delaunay::Delaunay,
    mesh::{Connectivity, Mesh, SideSet, SideSets},
    predicates::test::Lcg,
};
use crate::{
    math::{Quantity, Tensor},
    units::Angle,
};
use alloc::collections::BTreeMap;
use core::array::from_fn;

const APEXES: [usize; 2] = [3, 4];

fn everywhere() -> Quantity<Angle> {
    Angle::degrees(180.0)
}

fn bipyramid(height: f64, three: bool) -> Mesh<3> {
    let points = vec![
        [1.0, 0.0, 0.0],
        [-0.5, 0.866_025_403_784_438_6, 0.0],
        [-0.5, -0.866_025_403_784_438_6, 0.0],
        [0.0, 0.0, height],
        [0.0, 0.0, -height],
    ];
    let tetrahedra = if three {
        vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]
    } else {
        vec![[0, 1, 2, 3], [0, 2, 1, 4]]
    };
    mesh_of(tetrahedra, points)
}

fn mesh_of(tetrahedra: Vec<[usize; 4]>, points: Vec<[f64; 3]>) -> Mesh<3> {
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        points.into(),
    )
        .into()
}

fn tetrahedra(mesh: &Mesh<3>) -> Vec<[usize; 4]> {
    mesh.iter()
        .flat_map(|block| match block {
            Connectivity::Tetrahedral(block) => block.iter().copied().collect::<Vec<_>>(),
            _ => panic!("not tetrahedra"),
        })
        .collect()
}

fn points(mesh: &Mesh<3>) -> Vec<[f64; 3]> {
    mesh.coordinates()
        .iter()
        .map(|point| from_fn(|axis| point[axis].value()))
        .collect()
}

fn signed(points: &[[f64; 3]], nodes: [usize; 4]) -> f64 {
    let [a, b, c, d] = nodes.map(|node| points[node]);
    let [u, v, w] = [b, c, d].map(|point| from_fn::<f64, 3, _>(|axis| point[axis] - a[axis]));
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

fn volume(mesh: &Mesh<3>) -> f64 {
    let points = points(mesh);
    tetrahedra(mesh)
        .into_iter()
        .map(|nodes| signed(&points, nodes).abs() / 6.0)
        .sum()
}

fn is_turned_one_way(mesh: &Mesh<3>) -> bool {
    let points = points(mesh);
    let signs: Vec<bool> = tetrahedra(mesh)
        .into_iter()
        .map(|nodes| signed(&points, nodes) > 0.0)
        .collect();
    signs.iter().all(|&sign| sign == signs[0])
        && tetrahedra(mesh)
            .into_iter()
            .all(|nodes| signed(&points, nodes) != 0.0)
}

fn boundary(mesh: &Mesh<3>) -> Vec<[usize; 3]> {
    let mut count = BTreeMap::new();
    for nodes in tetrahedra(mesh) {
        for skip in 0..4 {
            let mut face: Vec<usize> = (0..4).filter(|&i| i != skip).map(|i| nodes[i]).collect();
            face.sort_unstable();
            *count.entry([face[0], face[1], face[2]]).or_insert(0) += 1;
        }
    }
    count
        .into_iter()
        .filter(|&(_, number)| number == 1)
        .map(|(face, _)| face)
        .collect()
}

fn smallest(mesh: &Mesh<3>) -> f64 {
    mesh.minimum_dihedral_angles()
        .unwrap()
        .iter()
        .map(|angle| angle.in_degrees())
        .fold(f64::INFINITY, f64::min)
}

fn sorted(mut tetrahedra: Vec<[usize; 4]>) -> Vec<[usize; 4]> {
    tetrahedra
        .iter_mut()
        .for_each(|nodes| nodes.sort_unstable());
    tetrahedra.sort_unstable();
    tetrahedra
}

#[test]
fn two_flat_tetrahedra_become_three_around_the_line_between_their_apexes() {
    let mut mesh = bipyramid(0.1, false);
    let (before, size, covered, faces) = (
        smallest(&mesh),
        volume(&mesh),
        volume(&mesh),
        boundary(&mesh),
    );
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!(
        (report.two_to_three, report.three_to_two, report.limited),
        (1, 0, false)
    );
    assert!((report.before.in_degrees() - before).abs() < 1e-9);
    assert!((report.after.in_degrees() - smallest(&mesh)).abs() < 1e-9);
    assert!(report.after.in_degrees() > before + 10.0);
    let elements = tetrahedra(&mesh);
    assert_eq!(elements.len(), 3);
    assert!(
        elements
            .iter()
            .all(|nodes| APEXES.iter().all(|apex| nodes.contains(apex)))
    );
    assert!((volume(&mesh) - covered).abs() < 1e-12 * size);
    assert_eq!(boundary(&mesh), faces);
    assert!(is_turned_one_way(&mesh));
}

#[test]
fn three_tall_tetrahedra_become_two_on_the_triangle_between_their_edges() {
    let mut mesh = bipyramid(1.5, true);
    let (before, size, faces) = (smallest(&mesh), volume(&mesh), boundary(&mesh));
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!(
        (report.two_to_three, report.three_to_two, report.limited),
        (0, 1, false)
    );
    assert!(report.after.in_degrees() > before + 3.0);
    assert!((report.after.in_degrees() - smallest(&mesh)).abs() < 1e-9);
    assert_eq!(
        sorted(tetrahedra(&mesh)),
        sorted(vec![[0, 1, 2, 3], [0, 1, 2, 4]])
    );
    assert!((volume(&mesh) - size).abs() < 1e-12 * size);
    assert_eq!(boundary(&mesh), faces);
    assert!(is_turned_one_way(&mesh));
}

#[test]
fn what_is_as_good_as_it_gets_is_left_as_it_is() {
    for (height, three) in [(0.1, true), (1.5, false)] {
        let mut mesh = bipyramid(height, three);
        let before = tetrahedra(&mesh);
        let report = mesh.flip_below(everywhere()).unwrap();
        assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
        assert_eq!(report.before, report.after);
        assert_eq!(tetrahedra(&mesh), before);
    }
}

#[test]
fn a_flip_is_not_made_where_the_line_between_the_apexes_misses_the_triangle() {
    let mut mesh = mesh_of(
        vec![[0, 1, 2, 3], [0, 2, 1, 4]],
        vec![
            [1.0, 0.0, 0.0],
            [-0.5, 0.866_025_403_784_438_6, 0.0],
            [-0.5, -0.866_025_403_784_438_6, 0.0],
            [0.0, 0.0, 0.1],
            [2.4, 0.0, -0.1],
        ],
    );
    let before = tetrahedra(&mesh);
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    assert_eq!(tetrahedra(&mesh), before);
}

#[test]
fn a_tetrahedron_that_a_side_set_names_is_left_as_it_is() {
    let mut mesh = bipyramid(0.1, false);
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(1, 3)])]));
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    assert_eq!(tetrahedra(&mesh), vec![[0, 1, 2, 3], [0, 2, 1, 4]]);
}

#[test]
fn no_flip_is_made_from_one_block_into_another() {
    let points = bipyramid(0.1, false).coordinates().clone();
    let blocks = |split: bool| -> Mesh<3> {
        let connectivities = if split {
            vec![
                Connectivity::Tetrahedral(vec![[0, 1, 2, 3]].into()),
                Connectivity::Tetrahedral(vec![[0, 2, 1, 4]].into()),
            ]
        } else {
            vec![Connectivity::Tetrahedral(
                vec![[0, 1, 2, 3], [0, 2, 1, 4]].into(),
            )]
        };
        (connectivities, points.clone()).into()
    };
    let report = blocks(true).flip_below(everywhere()).unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    let report = blocks(false).flip_below(everywhere()).unwrap();
    assert_eq!(report.two_to_three, 1);
}

#[test]
fn no_flip_is_made_from_one_label_into_another_and_the_labels_are_kept() {
    let points = bipyramid(0.1, false).coordinates().clone();
    let labeled = |labels: Vec<usize>| -> Mesh<3> {
        let mut block = Connectivity::Tetrahedral(vec![[0, 1, 2, 3], [0, 2, 1, 4]].into());
        block.label_elements(labels);
        (vec![block], points.clone()).into()
    };
    let mut different = labeled(vec![1, 2]);
    assert_eq!(different.flip_below(everywhere()).unwrap().two_to_three, 0);
    assert_eq!(
        different.connectivities()[0].element_labels(),
        Some(&[1, 2][..])
    );
    let mut same = labeled(vec![7, 7]);
    assert_eq!(same.flip_below(everywhere()).unwrap().two_to_three, 1);
    assert_eq!(
        same.connectivities()[0].element_labels(),
        Some(&[7, 7, 7][..])
    );
}

#[test]
fn the_side_sets_follow_the_elements_that_they_name_when_others_are_flipped() {
    let mut points = points(&bipyramid(1.5, true));
    points.push([0.5, 1.5, 2.0]);
    let mut mesh = mesh_of(
        vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4], [0, 1, 3, 5]],
        points,
    );
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(3, 0)])]));
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 1));
    let named = mesh.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(named.len(), 1);
    assert_eq!(named[0].1, 0);
    assert_eq!(tetrahedra(&mesh)[named[0].0], [0, 1, 3, 5]);
}

#[test]
fn a_mesh_that_is_not_all_tetrahedra_is_refused() {
    let mut mesh: Mesh<3> = (
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    )
        .into();
    assert!(mesh.flip_below(everywhere()).is_err());
}

fn delaunay_mesh(seed: u64, count: usize) -> Mesh<3> {
    let mut random = Lcg(seed);
    let points: Vec<[f64; 3]> = (0..count).map(|_| from_fn(|_| random.unit())).collect();
    let delaunay = Delaunay::try_from(Coordinates::<3>::from(points.clone())).unwrap();
    let tetrahedra = (0..delaunay.number_of_elements())
        .map(|element| {
            let mut nodes: [usize; 4] = from_fn(|slot| delaunay.element(element)[slot]);
            if signed(&points, nodes) < 0.0 {
                nodes.swap(0, 1);
            }
            nodes
        })
        .collect();
    mesh_of(tetrahedra, points)
}

#[test]
fn flipping_a_delaunay_mesh_of_random_points_keeps_what_it_fills_and_never_lowers_the_angle() {
    let mut removals = 0;
    for seed in 1..=4 {
        let mut mesh = delaunay_mesh(seed, 150);
        let (before, size, faces, number) = (
            smallest(&mesh),
            volume(&mesh),
            boundary(&mesh),
            tetrahedra(&mesh).len(),
        );
        assert!(is_turned_one_way(&mesh));
        let report = mesh.flip_below(everywhere()).unwrap();
        assert!(report.two_to_three + report.three_to_two > 0, "seed {seed}");
        removals += report.edge_removals;
        assert!(!report.limited);
        assert!(
            tetrahedra(&mesh).len() <= number + report.two_to_three,
            "seed {seed}"
        );
        assert!((volume(&mesh) - size).abs() < 1e-12 * size, "seed {seed}");
        assert_eq!(boundary(&mesh), faces, "seed {seed}");
        assert!(is_turned_one_way(&mesh), "seed {seed}");
        assert!(smallest(&mesh) >= before - 1e-9, "seed {seed}");
        assert!((report.after.in_degrees() - smallest(&mesh)).abs() < 1e-9);
        assert!(report.after >= report.before, "seed {seed}");
        let again = mesh.flip_below(everywhere()).unwrap();
        assert_eq!(
            (again.two_to_three, again.three_to_two),
            (0, 0),
            "seed {seed}"
        );
    }
    assert!(removals > 0);
}

#[test]
fn flips_stop_at_the_limit_and_say_so() {
    let mesh = bipyramid(0.1, false);
    let mut tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
    let report = tetrahedra.flip(mesh.coordinates(), 0, Angle::degrees(180.0));
    assert!(report.limited);
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    let report = tetrahedra.flip(mesh.coordinates(), 10, Angle::degrees(180.0));
    assert!(!report.limited);
    assert_eq!(report.two_to_three, 1);
}

#[test]
fn the_elements_of_each_node_are_found_again_after_the_flips() {
    let mut mesh = bipyramid(0.1, false);
    assert_eq!(mesh.node_element_connectivity()[3].len(), 1);
    assert_eq!(mesh.node_node_connectivity()[3].len(), 3);
    mesh.flip_below(everywhere()).unwrap();
    assert_eq!(mesh.node_element_connectivity()[3].len(), 3);
    assert_eq!(mesh.node_node_connectivity()[3].len(), 4);
}

#[test]
fn a_flip_is_not_made_where_the_line_between_the_apexes_goes_through_an_edge() {
    let middle = [0.25, 0.433_012_701_892_219_3];
    let mut mesh = mesh_of(
        vec![[0, 1, 2, 3], [0, 2, 1, 4]],
        vec![
            [1.0, 0.0, 0.0],
            [-0.5, 0.866_025_403_784_438_6, 0.0],
            [-0.5, -0.866_025_403_784_438_6, 0.0],
            [middle[0], middle[1], 0.1],
            [middle[0], middle[1], -0.1],
        ],
    );
    let before = tetrahedra(&mesh);
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    assert_eq!(tetrahedra(&mesh), before);
}

#[test]
fn tetrahedra_that_are_not_turned_the_same_way_are_left_as_they_are() {
    let mut mesh = mesh_of(
        vec![[0, 1, 2, 3], [0, 1, 2, 4]],
        points(&bipyramid(0.1, false)),
    );
    let report = mesh.flip_below(everywhere()).unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
}

#[test]
fn tetrahedra_that_are_all_over_thirty_degrees_are_not_tried_from_unless_asked() {
    let mut mesh = bipyramid(0.3, false);
    assert!(smallest(&mesh) > 30.0);
    let report = mesh.flip_tetrahedra().unwrap();
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    assert_eq!(mesh.flip_below(everywhere()).unwrap().two_to_three, 1);
}
