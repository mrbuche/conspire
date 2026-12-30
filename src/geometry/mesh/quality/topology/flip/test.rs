use super::super::{
    adjacency::Tetrahedra,
    size::{Bounds, circumradius},
};
use crate::geometry::delaunay::shortest_edge;
use crate::geometry::{
    Coordinate, Coordinates,
    delaunay::Delaunay,
    mesh::{Connectivity, Improvement, Mesh, SideSet, SideSets},
    predicates::{orient3d, test::Lcg},
};
use crate::{
    math::{CrossProduct, Quantity, Tensor},
    units::{Angle, Length},
};
use alloc::collections::BTreeMap;
use core::{array::from_fn, cmp::Ordering};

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
fn labels_do_not_stop_a_flip_and_the_elements_that_it_makes_have_labels_that_are_all_different() {
    let points = bipyramid(0.1, false).coordinates().clone();
    let mut block = Connectivity::Tetrahedral(vec![[0, 1, 2, 3], [0, 2, 1, 4]].into());
    block.label_elements(vec![1, 2]);
    let mut mesh: Mesh<3> = (vec![block], points).into();
    assert_eq!(mesh.flip_below(everywhere()).unwrap().two_to_three, 1);
    let mut labels = mesh.connectivities()[0].element_labels().unwrap().to_vec();
    labels.sort_unstable();
    assert_eq!(labels, vec![1, 2, 3]);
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
    let report = tetrahedra.flip(
        mesh.coordinates(),
        &mut tetrahedra.angles(mesh.coordinates()),
        0,
        Angle::degrees(180.0),
        Bounds::size(Length::meters(f64::INFINITY)),
    );
    assert!(report.limited);
    assert_eq!((report.two_to_three, report.three_to_two), (0, 0));
    let report = tetrahedra.flip(
        mesh.coordinates(),
        &mut tetrahedra.angles(mesh.coordinates()),
        10,
        Angle::degrees(180.0),
        Bounds::size(Length::meters(f64::INFINITY)),
    );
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

fn finer_but_larger() -> Mesh<3> {
    let points = vec![
        [0.4053564470239419, 0.3750637424996771, 0.16110986685327933],
        [0.7105517646679608, 0.19086232426305583, 0.36788756389584765],
        [0.4972437281662916, 0.8339326736985633, 0.0247229298691799],
        [0.5138174240008747, 0.4627862207430956, 0.09772016619632873],
        [0.5316099724915792, 0.5055098933218662, 0.3553651295389433],
    ];
    let mut tetrahedra = vec![[0, 1, 2, 3], [0, 2, 1, 4]];
    tetrahedra.iter_mut().for_each(|nodes| {
        if signed(&points, *nodes) < 0.0 {
            nodes.swap(0, 1);
        }
    });
    mesh_of(tetrahedra, points)
}

fn largest_radius(mesh: &Mesh<3>, tetrahedra: &[[usize; 4]]) -> f64 {
    let points = mesh.coordinates();
    tetrahedra
        .iter()
        .map(|nodes| circumradius(nodes.map(|node| &points[node])).value())
        .fold(0.0, f64::max)
}

#[test]
fn a_flip_that_raises_the_angle_is_not_made_if_it_makes_a_tetrahedron_larger_than_allowed() {
    let mesh = finer_but_larger();
    let (old, new) = (
        largest_radius(&mesh, &tetrahedra(&mesh)),
        largest_radius(&mesh, &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]),
    );
    assert!(new > 1.05 * old, "{old} and {new}");
    let flips = |limit: f64| {
        let mut tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
        let report = tetrahedra.flip(
            mesh.coordinates(),
            &mut tetrahedra.angles(mesh.coordinates()),
            10,
            Angle::degrees(180.0),
            Bounds::size(Length::meters(limit)),
        );
        report.two_to_three
    };
    assert_eq!(flips(f64::INFINITY), 1);
    assert_eq!(flips(1.01 * new), 1);
    assert_eq!(flips(0.5 * (old + new)), 0);
    assert_eq!(flips(0.0), 0);
    assert_eq!(
        finer_but_larger()
            .flip_below(everywhere())
            .unwrap()
            .two_to_three,
        0
    );
}

#[test]
fn a_flip_makes_tetrahedra_that_are_larger_than_the_limit_if_those_that_it_takes_out_are() {
    let mesh = bipyramid(0.1, false);
    let mut tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
    let report = tetrahedra.flip(
        mesh.coordinates(),
        &mut tetrahedra.angles(mesh.coordinates()),
        10,
        Angle::degrees(180.0),
        Bounds::size(Length::meters(0.0)),
    );
    assert_eq!(report.two_to_three, 1);
}

fn finer_but_stretched() -> Mesh<3> {
    let points = vec![
        [0.8503724006674462, 0.5707705594465571, 0.20311304077399328],
        [0.22801734653263095, 0.07461522415926214, 0.5674109745471777],
        [0.6017498360432239, 0.7021446521651524, 0.7956699490364891],
        [0.8640477578791327, 0.4474772403949273, 0.4267787139775948],
        [0.5731197793022522, 0.664866376353322, 0.2835608269923401],
    ];
    let mut tetrahedra = vec![[0, 1, 2, 3], [0, 2, 1, 4]];
    tetrahedra.iter_mut().for_each(|nodes| {
        if signed(&points, *nodes) < 0.0 {
            nodes.swap(0, 1);
        }
    });
    mesh_of(tetrahedra, points)
}

fn largest_ratio(mesh: &Mesh<3>, tetrahedra: &[[usize; 4]]) -> f64 {
    let points = mesh.coordinates();
    tetrahedra
        .iter()
        .map(|nodes| {
            let corners = nodes.map(|node| &points[node]);
            circumradius(corners).ratio(shortest_edge(&corners)).value()
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_flip_that_raises_the_angle_is_not_made_if_it_makes_the_ratio_larger_than_allowed() {
    let mesh = finer_but_stretched();
    let (old, new) = (
        largest_ratio(&mesh, &tetrahedra(&mesh)),
        largest_ratio(&mesh, &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]),
    );
    assert!(new > old, "{old} and {new}");
    let flips = |ratio: Option<f64>| {
        let mut tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
        let bounds = Bounds {
            size: Length::meters(f64::INFINITY),
            ratio,
        };
        let report = tetrahedra.flip(
            mesh.coordinates(),
            &mut tetrahedra.angles(mesh.coordinates()),
            10,
            Angle::degrees(180.0),
            bounds,
        );
        report.two_to_three
    };
    assert_eq!(flips(None), 1);
    assert_eq!(flips(Some(1.01 * new)), 1);
    assert_eq!(flips(Some(0.5 * (old + new))), 0);
    assert_eq!(flips(Some(0.0)), 0);
    let flat = bipyramid(0.1, false);
    let mut tetrahedra = Tetrahedra::from_mesh(&flat).unwrap();
    let bounds = Bounds {
        size: Length::meters(f64::INFINITY),
        ratio: Some(0.0),
    };
    let report = tetrahedra.flip(
        flat.coordinates(),
        &mut tetrahedra.angles(flat.coordinates()),
        10,
        Angle::degrees(180.0),
        bounds,
    );
    assert_eq!(report.two_to_three, 1);
}

#[test]
fn a_mesh_with_the_numbers_of_its_elements_for_labels_is_flipped_as_one_without_labels_is() {
    let sets = |mesh: &Mesh<3>| {
        let mut sets = tetrahedra(mesh);
        sets.iter_mut().for_each(|nodes| nodes.sort_unstable());
        sets.sort_unstable();
        sets
    };
    for seed in 1..=3 {
        let plain = delaunay_mesh(seed, 80);
        let number = tetrahedra(&plain).len();
        let mut block = Connectivity::Tetrahedral(tetrahedra(&plain).into());
        block.label_elements((1..=number).collect());
        let mut numbered = Mesh::from((vec![block], plain.coordinates().clone()));
        let mut plain = plain;
        let flips = plain.flip_below(everywhere()).unwrap();
        assert!(flips.two_to_three + flips.three_to_two + flips.edge_removals > 0);
        numbered.flip_below(everywhere()).unwrap();
        assert!(sets(&plain) == sets(&numbered), "seed {seed}");
        let mut labels = numbered.connectivities()[0]
            .element_labels()
            .unwrap()
            .to_vec();
        assert_eq!(labels.len(), tetrahedra(&numbered).len());
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), tetrahedra(&numbered).len());
    }
}

#[test]
fn a_side_set_that_names_an_element_that_the_mesh_does_not_have_is_left_as_it_is() {
    let mut mesh = bipyramid(0.1, false);
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(7, 0)])]));
    assert_eq!(mesh.flip_below(everywhere()).unwrap().two_to_three, 1);
    let sides = mesh.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(sides, vec![(7, 0)]);
}

#[test]
fn a_tangled_mesh_stays_conforming_and_has_fewer_inverted_tetrahedra() {
    let mut random = Lcg(1);
    let (mut before, mut after) = (0, 0);
    for _ in 0..100 {
        let mut points: Vec<[_; 3]> = (0..8)
            .map(|corner| from_fn(|axis| (corner >> axis & 1).into()))
            .collect();
        points.extend((0..30).map(|_| from_fn(|_| 0.1 + 0.8 * random.unit())));
        let delaunay = Delaunay::try_from(Coordinates::from(points.clone())).unwrap();
        let nodes = (0..delaunay.number_of_elements())
            .map(|element| from_fn(|slot| delaunay.element(element)[slot]))
            .collect();
        points.iter_mut().skip(8).take(4).for_each(|point| {
            point.iter_mut().for_each(|x| {
                *x = (*x + 0.4 * (random.unit() - 0.5)).clamp(0.02, 0.98);
            })
        });
        let mut mesh = mesh_of(nodes, points);
        let (invalid, volume, _) = state(&mesh);
        mesh.improve_tetrahedra(Improvement::default().rounds(3))
            .unwrap();
        assert!(Tetrahedra::from_mesh(&mesh).is_ok());
        let (left, sum, size) = state(&mesh);
        assert!(left <= invalid);
        assert!((sum - volume).abs() < 1e-9);
        assert!(left > 0 || (size - volume).abs() < 1e-9);
        before += invalid;
        after += left;
    }
    assert!(2 * after < before, "{after} {before}");
}

fn state(mesh: &Mesh<3>) -> (usize, f64, f64) {
    let points = points(mesh);
    tetrahedra(mesh)
        .iter()
        .fold((0, 0.0, 0.0), |(invalid, sum, size), nodes| {
            let [a, b, c, d] = nodes.map(|node| Coordinate::<3>::from(points[node]));
            let volume = (((&b - &a).cross(&(&c - &a))) * (&d - &a)).value() / 6.0;
            let wrong = orient3d(&a, &b, &c, &d) != Ordering::Less;
            (
                invalid + usize::from(wrong),
                sum + volume,
                size + volume.abs(),
            )
        })
}

fn quad(height: f64) -> Mesh<3> {
    mesh_of(
        vec![
            [0, 1, 2, 4],
            [0, 2, 3, 4],
            [1, 0, 3, 5],
            [2, 1, 3, 5],
            [0, 1, 3, 2],
        ],
        vec![
            [-1.0, -1.0, height],
            [1.0, -1.0, -height],
            [1.0, 1.0, height],
            [-1.0, 1.0, -height],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
    )
}

fn cap(depth: f64) -> Mesh<3> {
    mesh_of(
        vec![
            [0, 1, 2, 4],
            [0, 2, 1, 3],
            [1, 0, 3, 5],
            [2, 1, 3, 5],
            [0, 2, 3, 5],
        ],
        vec![
            [1.0, 0.0, 0.0],
            [-0.5, 0.9, 0.0],
            [-0.5, -0.9, 0.0],
            [0.0, 0.0, -depth],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
    )
}

#[test]
fn inverted_and_flat_tetrahedra_are_flipped_out() {
    for mesh in [quad(0.0), quad(-0.1), cap(0.0), cap(-0.1)] {
        let (invalid, volume, _) = state(&mesh);
        assert!(invalid > 0);
        let mut flipped = mesh;
        flipped.flip_tetrahedra().unwrap();
        let (left, sum, size) = state(&flipped);
        assert_eq!(left, 0);
        assert!((sum - volume).abs() < 1e-12 && (size - volume).abs() < 1e-12);
    }
}

#[test]
fn a_mesh_that_is_numbered_both_ways_has_nothing_taken_to_be_inverted() {
    let mut nodes = tetrahedra(&quad(0.1));
    nodes[0].swap(0, 1);
    let mesh = mesh_of(nodes, points(&quad(0.1)));
    let tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
    assert!(!tetrahedra.is_repairable());
    assert!(Tetrahedra::from_mesh(&quad(-0.1)).unwrap().is_repairable());
}

#[test]
fn a_flat_tetrahedron_that_a_side_set_names_is_left() {
    let mut mesh = quad(0.0);
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(4, 0)])]));
    mesh.flip_tetrahedra().unwrap();
    assert_eq!(state(&mesh).0, 1);
}
