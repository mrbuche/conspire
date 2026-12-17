use super::{
    super::{adjacency::Tetrahedra, size::circumradius},
    Improvement,
};
use crate::geometry::delaunay::shortest_edge;
use crate::{
    geometry::{
        Coordinates,
        csg::Sphere,
        delaunay::{Delaunay, SurfaceCriteria, VolumeCriteria},
        mesh::{Connectivity, Mesh, SideSet, SideSets},
        predicates::{orient3d, test::Lcg},
    },
    math::{Labels, Quantity, Tensor},
    units::{Angle, Length},
};
use alloc::collections::{BTreeMap, BTreeSet};
use core::array::from_fn;

const POINTS: usize = 60;

fn degrees(value: f64) -> Quantity<Angle> {
    Angle::degrees(value)
}

fn elements(mesh: &Mesh<3>) -> Vec<[usize; 4]> {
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
    elements(mesh)
        .into_iter()
        .map(|nodes| signed(&points, nodes).abs() / 6.0)
        .sum()
}

fn surface(mesh: &Mesh<3>) -> (Vec<[usize; 3]>, bool) {
    let mut faces = BTreeMap::<[usize; 3], usize>::new();
    for nodes in elements(mesh) {
        for skip in 0..4 {
            let mut face: Vec<usize> = (0..4).filter(|&i| i != skip).map(|i| nodes[i]).collect();
            face.sort_unstable();
            *faces.entry([face[0], face[1], face[2]]).or_default() += 1;
        }
    }
    assert!(faces.values().all(|&number| number <= 2));
    let outer: Vec<[usize; 3]> = faces
        .into_iter()
        .filter(|&(_, number)| number == 1)
        .map(|(face, _)| face)
        .collect();
    let mut edges = BTreeMap::<[usize; 2], usize>::new();
    for [a, b, c] in &outer {
        for edge in [[*a, *b], [*a, *c], [*b, *c]] {
            *edges.entry(edge).or_default() += 1;
        }
    }
    let closed = edges.values().all(|&number| number == 2);
    (outer, closed)
}

fn as_sets(mesh: &Mesh<3>) -> Vec<[usize; 4]> {
    let mut sets = elements(mesh);
    sets.iter_mut().for_each(|nodes| nodes.sort_unstable());
    sets.sort_unstable();
    sets
}

fn smallest(mesh: &Mesh<3>) -> Quantity<Angle> {
    mesh.minimum_dihedral_angles()
        .unwrap()
        .into_iter()
        .fold(Angle::radians(f64::INFINITY), Quantity::min)
}

fn delaunay_mesh(seed: u64) -> Mesh<3> {
    let mut random = Lcg(seed);
    let points: Vec<[f64; 3]> = (0..POINTS).map(|_| from_fn(|_| random.unit())).collect();
    mesh_of_points(points)
}

fn mesh_of_points(points: Vec<[f64; 3]>) -> Mesh<3> {
    let delaunay = Delaunay::try_from(Coordinates::<3>::from(points.clone())).unwrap();
    let tetrahedra: Vec<[usize; 4]> = (0..delaunay.number_of_elements())
        .map(|element| {
            let mut nodes: [usize; 4] = from_fn(|slot| delaunay.element(element)[slot]);
            if signed(&points, nodes) < 0.0 {
                nodes.swap(0, 1);
            }
            nodes
        })
        .collect();
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        points.into(),
    )
        .into()
}

#[test]
fn the_settings_are_what_they_were_made_to_be() {
    let defaults = Improvement::new();
    assert_eq!(defaults, Improvement::default());
    assert_eq!(defaults.insertion_angle, degrees(20.0));
    assert_eq!(defaults.sliver_angle, degrees(10.0));
    assert_eq!(defaults.sliver_distance, None);
    assert_eq!(defaults.size_limit, None);
    assert_eq!(defaults.radius_edge_limit, None);
    assert_eq!(defaults.rounds, 1);
    let made = Improvement::new()
        .insertion_angle(degrees(15.0))
        .sliver_angle(degrees(5.0))
        .sliver_distance(Length::meters(0.5))
        .size_limit(Length::meters(0.25))
        .radius_edge_limit(1.5)
        .rounds(7);
    assert_eq!(made.insertion_angle, degrees(15.0));
    assert_eq!(made.sliver_angle, degrees(5.0));
    assert_eq!(made.sliver_distance, Some(Length::meters(0.5)));
    assert_eq!(made.size_limit, Some(Length::meters(0.25)));
    assert_eq!(made.radius_edge_limit, Some(1.5));
    assert_eq!(made.rounds, 7);
}

#[test]
fn by_default_the_angle_goes_up_and_what_is_filled_and_the_surface_are_kept() {
    let (mut raised, mut three_to_two, mut removals) = (0, 0, 0);
    for seed in 1..=3 {
        let mut mesh = delaunay_mesh(seed);
        let (size, faces, before, old) = (
            volume(&mesh),
            surface(&mesh),
            smallest(&mesh),
            points(&mesh),
        );
        let report = mesh.improve_tetrahedra(Improvement::new()).unwrap();
        assert_eq!(report.rounds, 1, "seed {seed}");
        assert!(report.inserted > 0, "seed {seed}");
        assert!(
            report.two_to_three + report.three_to_two + report.edge_removals > 0,
            "seed {seed}"
        );
        assert_eq!(
            (report.slivers_removed, report.surface_moved),
            (0, Length::meters(0.0))
        );
        assert_eq!(report.before, before);
        assert_eq!(report.after, smallest(&mesh));
        assert!(report.after >= report.before, "seed {seed}");
        raised += usize::from(report.after > report.before);
        three_to_two += report.three_to_two;
        removals += report.edge_removals;
        assert!(!report.limited);
        assert_eq!(mesh.coordinates().len(), POINTS + report.inserted);
        assert_eq!(points(&mesh)[..POINTS], old[..]);
        assert!((volume(&mesh) - size).abs() < 1e-12 * size, "seed {seed}");
        assert_eq!(surface(&mesh), faces, "seed {seed}");
        let coordinates = mesh.coordinates();
        let ways: BTreeSet<_> = elements(&mesh)
            .into_iter()
            .map(|nodes| {
                let [a, b, c, d] = nodes.map(|node| &coordinates[node]);
                orient3d(a, b, c, d)
            })
            .collect();
        assert_eq!(ways.len(), 1, "seed {seed}");
        let used: BTreeSet<usize> = elements(&mesh).into_iter().flatten().collect();
        assert_eq!(used.len(), POINTS + report.inserted, "seed {seed}");
    }
    assert!(raised >= 1, "{raised}");
    assert!(
        three_to_two > 0 && removals > 0,
        "{three_to_two} and {removals}"
    );
}

#[test]
fn one_round_is_the_same_as_the_steps_one_after_another() {
    for seed in 1..=2 {
        let mut together = delaunay_mesh(seed);
        together
            .improve_tetrahedra(Improvement::new().rounds(1))
            .unwrap();
        let mut apart = delaunay_mesh(seed);
        apart.flip_tetrahedra().unwrap();
        apart.insert_vertices(degrees(20.0)).unwrap();
        apart.flip_tetrahedra().unwrap();
        assert!(as_sets(&together) == as_sets(&apart), "seed {seed}");
        assert_eq!(together.coordinates(), apart.coordinates(), "seed {seed}");
        let settings = Improvement::new()
            .rounds(1)
            .sliver_distance(Length::meters(10.0))
            .sliver_angle(degrees(15.0));
        let mut together = delaunay_mesh(seed);
        together.improve_tetrahedra(settings).unwrap();
        let mut apart = delaunay_mesh(seed);
        apart.flip_tetrahedra().unwrap();
        apart
            .remove_surface_slivers(Length::meters(10.0), degrees(15.0))
            .unwrap();
        apart.insert_vertices(degrees(20.0)).unwrap();
        apart.flip_tetrahedra().unwrap();
        assert!(as_sets(&together) == as_sets(&apart), "seed {seed}");
        assert_eq!(together.coordinates(), apart.coordinates(), "seed {seed}");
    }
}

#[test]
fn with_a_distance_the_slivers_on_the_surface_are_taken_out_and_the_surface_stays_closed() {
    let mut taken = 0;
    for seed in 1..=3 {
        let mut mesh = delaunay_mesh(seed);
        let before = surface(&mesh);
        let report = mesh
            .improve_tetrahedra(Improvement::new().sliver_distance(Length::meters(10.0)))
            .unwrap();
        taken += report.slivers_removed;
        let (faces, closed) = surface(&mesh);
        assert!(closed, "seed {seed}");
        assert_eq!(report.slivers_removed > 0, faces != before.0, "seed {seed}");
        assert!(
            report.surface_moved > Length::meters(0.0) || report.slivers_removed == 0,
            "seed {seed}"
        );
        assert!(report.surface_moved <= Length::meters(10.0));
    }
    assert!(taken > 0);
}

#[test]
fn a_tolerance_that_is_too_small_takes_out_none() {
    let mut mesh = delaunay_mesh(1);
    let before = surface(&mesh);
    let report = mesh
        .improve_tetrahedra(Improvement::new().sliver_distance(Length::meters(1e-12)))
        .unwrap();
    assert_eq!(report.slivers_removed, 0);
    assert_eq!(surface(&mesh), before);
}

#[test]
fn no_rounds_change_nothing_and_it_stops_once_a_round_changes_nothing() {
    let mut mesh = delaunay_mesh(2);
    let (before, old) = (elements(&mesh), mesh.coordinates().clone());
    let report = mesh
        .improve_tetrahedra(Improvement::new().rounds(0))
        .unwrap();
    assert_eq!(report.rounds, 0);
    assert_eq!(report.before, report.after);
    assert_eq!((elements(&mesh), mesh.coordinates()), (before, &old));
    let mut stopped = false;
    for seed in 1..=3 {
        let mut mesh = delaunay_mesh(seed);
        let report = mesh
            .improve_tetrahedra(Improvement::new().rounds(8))
            .unwrap();
        if report.rounds < 8 {
            stopped = true;
            let again = mesh
                .improve_tetrahedra(Improvement::new().rounds(1))
                .unwrap();
            assert_eq!(
                (
                    again.two_to_three,
                    again.three_to_two,
                    again.edge_removals,
                    again.inserted
                ),
                (0, 0, 0, 0),
                "seed {seed}"
            );
        }
    }
    assert!(stopped);
}

#[test]
fn tetrahedra_that_a_side_set_names_are_left_and_labels_stay_different() {
    let mut mesh = delaunay_mesh(3);
    let number = elements(&mesh).len();
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(
        (0..number).map(|element| (element, 0)).collect(),
    )]));
    let before = elements(&mesh);
    let report = mesh.improve_tetrahedra(Improvement::new()).unwrap();
    assert_eq!(
        (
            report.two_to_three,
            report.three_to_two,
            report.edge_removals,
            report.inserted
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(elements(&mesh), before);
    let mesh = delaunay_mesh(3);
    let tetrahedra = elements(&mesh);
    let mut block = Connectivity::Tetrahedral(tetrahedra.into());
    block.label_elements((0..number).collect());
    let mut labeled = Mesh::from((vec![block], mesh.coordinates().clone()));
    assert!(
        labeled
            .improve_tetrahedra(Improvement::new())
            .unwrap()
            .inserted
            > 0
    );
    let mut labels = labeled.connectivities()[0]
        .element_labels()
        .unwrap()
        .to_vec();
    assert_eq!(labels.len(), elements(&labeled).len());
    labels.sort_unstable();
    labels.dedup();
    assert_eq!(labels.len(), elements(&labeled).len());
}

#[test]
fn the_new_nodes_are_labeled_after_the_largest_of_the_others() {
    let mut mesh = delaunay_mesh(1);
    let labels: Vec<usize> = (0..POINTS).map(|node| 500 + node).collect();
    mesh.node_labels = Some(Labels::new(labels.clone(), POINTS));
    let inserted = mesh
        .improve_tetrahedra(Improvement::new())
        .unwrap()
        .inserted;
    let now = mesh.node_labels.as_ref().unwrap().as_slice();
    assert_eq!(now[..POINTS], labels[..]);
    assert_eq!(now[POINTS..], (560..560 + inserted).collect::<Vec<_>>());
}

#[test]
fn a_mesh_that_is_not_all_tetrahedra_is_refused() {
    let mut mesh = Mesh::from((
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    ));
    assert!(mesh.improve_tetrahedra(Improvement::new()).is_err());
}

#[test]
fn nodes_are_put_in_under_the_angle_that_is_given() {
    let put_in = |angle: f64| {
        delaunay_mesh(2)
            .improve_tetrahedra(Improvement::new().insertion_angle(degrees(angle)))
            .unwrap()
            .inserted
    };
    let (none, usual, wide) = (put_in(0.0), put_in(20.0), put_in(40.0));
    assert_eq!(none, 0);
    assert!(usual > 0 && wide > usual, "{usual} and {wide}");
}

fn largest_radius(mesh: &Mesh<3>) -> f64 {
    Tetrahedra::from_mesh(mesh)
        .unwrap()
        .largest_circumradius(mesh.coordinates())
        .value()
}

fn ball_mesh() -> Mesh<3> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let bounds = [[-1.0; 3].into(), [1.0; 3].into()];
    let criteria = VolumeCriteria::new(
        SurfaceCriteria::new(
            degrees(25.0),
            Length::meters(0.3),
            Length::meters(0.01),
            50_000,
        ),
        2.0,
        Length::meters(0.35),
    );
    let mut delaunay = Delaunay::seeded(&ball, &bounds).unwrap();
    delaunay.refine_volume(&ball, &criteria);
    delaunay.carve(&ball)
}

#[test]
fn no_tetrahedron_is_made_larger_than_the_largest_the_mesh_had_unless_the_limit_allows_it() {
    let before = largest_radius(&ball_mesh());
    assert!(before <= 0.35);
    let mut kept = ball_mesh();
    let report = kept.improve_tetrahedra(Improvement::new()).unwrap();
    assert!(report.inserted > 0);
    assert!(largest_radius(&kept) <= before * (1.0 + 1e-12));
    let mut free = ball_mesh();
    free.improve_tetrahedra(Improvement::new().size_limit(Length::meters(f64::INFINITY)))
        .unwrap();
    assert!(largest_radius(&free) > 1.05 * before);
    assert!(as_sets(&free) != as_sets(&kept));
    let mut roomy = ball_mesh();
    roomy
        .improve_tetrahedra(Improvement::new().size_limit(Length::meters(0.5)))
        .unwrap();
    let roomy = largest_radius(&roomy);
    assert!(
        roomy > 1.1 * before && roomy <= 0.5 * (1.0 + 1e-12),
        "{roomy}"
    );
}

fn over_ratio(mesh: &Mesh<3>, ratio: f64) -> usize {
    let points = mesh.coordinates();
    elements(mesh)
        .into_iter()
        .filter(|nodes| {
            let corners = nodes.map(|node| &points[node]);
            let found = circumradius(corners).ratio(shortest_edge(&corners)).value();
            found > ratio * (1.0 + 1e-9)
        })
        .count()
}

#[test]
fn with_a_limit_on_the_ratio_no_tetrahedron_is_made_with_a_larger_one() {
    assert_eq!(over_ratio(&ball_mesh(), 2.0), 0);
    let mut free = ball_mesh();
    free.improve_tetrahedra(Improvement::new()).unwrap();
    assert!(over_ratio(&free, 2.0) > 0);
    let mut kept = ball_mesh();
    let report = kept
        .improve_tetrahedra(Improvement::new().radius_edge_limit(2.0))
        .unwrap();
    assert!(report.inserted > 0);
    assert_eq!(over_ratio(&kept, 2.0), 0);
}

fn slivers_that_share_a_node() -> Mesh<3> {
    let points = |shift: f64| -> Vec<[f64; 3]> {
        vec![
            [shift, 1.0, 0.0],
            [shift, -1.0, 0.0],
            [shift + 1.0, 0.0, 0.1],
            [shift - 1.0, 0.0, 0.1],
            [shift, 0.0, -1.0],
        ]
    };
    let mut all = points(0.0);
    all.extend(points(2.0));
    let tetrahedra = vec![
        [0, 1, 2, 3],
        [0, 1, 2, 4],
        [0, 1, 3, 4],
        [5, 6, 7, 2],
        [5, 6, 7, 9],
        [5, 6, 2, 9],
    ];
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        all.into(),
    )
        .into()
}

#[test]
fn slivers_that_share_a_node_are_not_both_taken_out_however_many_rounds_there_are() {
    for rounds in [1, 3] {
        let mut mesh = slivers_that_share_a_node();
        let report = mesh
            .improve_tetrahedra(
                Improvement::new()
                    .insertion_angle(degrees(0.0))
                    .sliver_angle(degrees(20.0))
                    .sliver_distance(Length::meters(1.0))
                    .rounds(rounds),
            )
            .unwrap();
        assert_eq!(report.slivers_removed, 1, "{rounds} rounds: {report:?}");
    }
}
