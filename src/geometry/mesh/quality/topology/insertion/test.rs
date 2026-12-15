use super::{
    super::{
        adjacency::Tetrahedra,
        dihedral::smallest as smallest_of,
        size::{Bounds, circumradius},
    },
    Limits,
};
use crate::geometry::delaunay::shortest_edge;
use crate::{
    geometry::{
        Coordinate, Coordinates,
        csg::Sphere,
        delaunay::{Delaunay, SurfaceCriteria, VolumeCriteria},
        mesh::{Connectivity, Mesh, SideSet},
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

fn surface(mesh: &Mesh<3>) -> Vec<[usize; 3]> {
    let mut faces = BTreeMap::<[usize; 3], usize>::new();
    for nodes in elements(mesh) {
        for skip in 0..4 {
            let mut face: Vec<usize> = (0..4).filter(|&i| i != skip).map(|i| nodes[i]).collect();
            face.sort_unstable();
            *faces.entry([face[0], face[1], face[2]]).or_default() += 1;
        }
    }
    assert!(faces.values().all(|&number| number <= 2));
    faces
        .into_iter()
        .filter(|&(_, number)| number == 1)
        .map(|(face, _)| face)
        .collect()
}

fn smallest(mesh: &Mesh<3>) -> Quantity<Angle> {
    mesh.minimum_dihedral_angles()
        .unwrap()
        .into_iter()
        .fold(Angle::radians(f64::INFINITY), Quantity::min)
}

fn under(mesh: &Mesh<3>, value: f64) -> usize {
    mesh.minimum_dihedral_angles()
        .unwrap()
        .into_iter()
        .filter(|&angle| angle < degrees(value))
        .count()
}

fn shortest(mesh: &Mesh<3>) -> f64 {
    let points = points(mesh);
    elements(mesh)
        .into_iter()
        .flat_map(|nodes| {
            (0..4).flat_map(move |first| {
                (first + 1..4).map(move |second| (nodes[first], nodes[second]))
            })
        })
        .map(|(a, b)| {
            (0..3)
                .map(|axis| (points[a][axis] - points[b][axis]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min)
}

fn delaunay_mesh(seed: u64) -> Mesh<3> {
    let mut random = Lcg(seed);
    let points: Vec<[f64; 3]> = (0..POINTS).map(|_| from_fn(|_| random.unit())).collect();
    let delaunay = Delaunay::try_from(Coordinates::from(points.clone())).unwrap();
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
fn nodes_are_put_in_where_that_keeps_what_is_filled_and_never_lowers_the_angle() {
    for seed in 1..=4 {
        let mut mesh = delaunay_mesh(seed);
        let (size, faces, before) = (volume(&mesh), surface(&mesh), smallest(&mesh));
        let old = points(&mesh);
        let (short, bad) = (shortest(&mesh), under(&mesh, 20.0));
        let report = mesh.insert_vertices(degrees(20.0)).unwrap();
        assert!(
            report.inserted > 0 && report.inserted <= bad,
            "seed {seed}: {} for {bad}",
            report.inserted
        );
        assert!(shortest(&mesh) >= short, "seed {seed}");
        assert_eq!(report.before, before);
        assert_eq!(report.after, smallest(&mesh));
        assert!(report.after >= report.before, "seed {seed}");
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
        assert_eq!(ways.len(), 1, "seed {seed}: {ways:?}");
        let used: BTreeSet<usize> = elements(&mesh).into_iter().flatten().collect();
        assert_eq!(used.len(), POINTS + report.inserted, "seed {seed}");
    }
}

#[test]
fn nothing_is_put_in_where_no_tetrahedron_is_under_the_angle() {
    let mut mesh = delaunay_mesh(1);
    let (before, old) = (elements(&mesh), mesh.coordinates().clone());
    let report = mesh.insert_vertices(degrees(0.0)).unwrap();
    assert_eq!(report.inserted, 0);
    assert_eq!(report.before, report.after);
    assert_eq!(elements(&mesh), before);
    assert_eq!(mesh.coordinates(), &old);
}

#[test]
fn a_tetrahedron_that_a_side_set_names_is_not_taken_into_a_cavity() {
    let mut mesh = delaunay_mesh(2);
    let number = elements(&mesh).len();
    mesh.set_side_sets(
        vec![SideSet::new(
            (0..number).map(|element| (element, 0)).collect(),
        )]
        .into(),
    );
    assert_eq!(mesh.insert_vertices(degrees(20.0)).unwrap().inserted, 0);
    let mut mesh = delaunay_mesh(2);
    let named: Vec<usize> = (0..number).step_by(7).collect();
    let nodes: Vec<[usize; 4]> = named
        .iter()
        .map(|&element| elements(&mesh)[element])
        .collect();
    mesh.set_side_sets(
        vec![SideSet::new(
            named.iter().map(|&element| (element, 0)).collect(),
        )]
        .into(),
    );
    assert!(mesh.insert_vertices(degrees(20.0)).unwrap().inserted > 0);
    let now = elements(&mesh);
    let sides = mesh.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(sides.len(), nodes.len());
    assert!(
        sides
            .iter()
            .zip(&nodes)
            .all(|(&(element, _), &nodes)| now[element] == nodes)
    );
}

#[test]
fn a_cavity_does_not_cross_from_one_label_into_another() {
    let labeled = |label: fn(usize) -> usize| -> Mesh<3> {
        let mesh = delaunay_mesh(3);
        let tetrahedra = elements(&mesh);
        let number = tetrahedra.len();
        let mut block = Connectivity::Tetrahedral(tetrahedra.into());
        block.label_elements((0..number).map(label).collect());
        (vec![block], mesh.coordinates().clone()).into()
    };
    let mut each = labeled(|element| element);
    assert_eq!(each.insert_vertices(degrees(20.0)).unwrap().inserted, 0);
    let mut same = labeled(|_| 9);
    assert!(same.insert_vertices(degrees(20.0)).unwrap().inserted > 0);
    let labels = same.connectivities()[0].element_labels().unwrap();
    assert_eq!(labels.len(), elements(&same).len());
    assert!(labels.iter().all(|&label| label == 9));
}

#[test]
fn the_new_nodes_are_labeled_after_the_largest_of_the_others() {
    let mut mesh = delaunay_mesh(4);
    let labels: Vec<usize> = (0..POINTS).map(|node| 1000 - node).collect();
    mesh.node_labels = Some(Labels::new(labels.clone(), POINTS));
    let inserted = mesh.insert_vertices(degrees(20.0)).unwrap().inserted;
    let now = mesh.node_labels.as_ref().unwrap().as_slice();
    assert_eq!(now.len(), POINTS + inserted);
    assert_eq!(now[..POINTS], labels[..]);
    assert_eq!(now[POINTS..], (1001..1001 + inserted).collect::<Vec<_>>());
}

#[test]
fn an_edge_to_a_new_node_cannot_be_much_shorter_than_those_of_its_cavity() {
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .into();
    let tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3]]).unwrap();
    let at = |x: f64| {
        let point = Coordinates::from(vec![[x, 0.0, 0.0]]);
        point[0].clone()
    };
    assert!(!tetrahedra.has_no_short_edge(&points, &[0], &at(0.49), 0.0));
    assert!(tetrahedra.has_no_short_edge(&points, &[0], &at(0.5), 0.0));
    assert!(!tetrahedra.has_no_short_edge(&points, &[0], &at(0.5), 0.26));
    assert!(tetrahedra.has_no_short_edge(&points, &[0], &at(0.5), 0.25));
}

#[test]
fn a_mesh_that_is_not_all_tetrahedra_is_refused() {
    let mut mesh = Mesh::from((
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    ));
    assert!(mesh.insert_vertices(degrees(20.0)).is_err());
}

fn best_cavity(
    tetrahedra: &Tetrahedra,
    points: &Coordinates<3>,
    slot: usize,
    point: &Coordinate<3>,
    size_limit: f64,
    ratio: Option<f64>,
) -> Option<(f64, Vec<usize>)> {
    let node = points.len();
    let at = |index: usize| if index == node { point } else { &points[index] };
    let way = tetrahedra.way(points, &[slot]).unwrap();
    let angle = |corners: [usize; 4]| smallest_of(corners.map(at)).in_degrees();
    let shortest = tetrahedra.shortest_edge(points, tetrahedra.slots());
    let mut cavity = vec![slot];
    let mut best: Option<(f64, Vec<usize>)> = None;
    loop {
        let mut faces = Vec::new();
        for &member in &cavity {
            for opposite in 0..4 {
                let across = tetrahedra.neighbor(member, opposite);
                if across.is_some_and(|across| cavity.contains(&across)) {
                    continue;
                }
                let mut corners = tetrahedra.nodes(member);
                corners[opposite] = node;
                let [a, b, c, d] = corners.map(at);
                let value = if orient3d(a, b, c, d) == way {
                    angle(corners)
                } else {
                    f64::NEG_INFINITY
                };
                faces.push((value, corners, across));
            }
        }
        let before = cavity
            .iter()
            .map(|&member| angle(tetrahedra.nodes(member)))
            .fold(f64::INFINITY, f64::min);
        let gain = faces
            .iter()
            .map(|face| face.0)
            .fold(f64::INFINITY, f64::min)
            - before;
        let kept = cavity.iter().all(|&member| {
            tetrahedra
                .nodes(member)
                .iter()
                .all(|node| faces.iter().any(|face| face.1.contains(node)))
        });
        let radius = |corners: [usize; 4]| circumradius(corners.map(at)).value();
        let cap = cavity
            .iter()
            .map(|&member| radius(tetrahedra.nodes(member)))
            .filter(|radius| radius.is_finite())
            .fold(size_limit, f64::max);
        let ratio_of = |corners: [usize; 4]| {
            let corners = corners.map(at);
            circumradius(corners).ratio(shortest_edge(&corners)).value()
        };
        let ratio_cap = ratio.map(|limit| {
            cavity
                .iter()
                .map(|&member| ratio_of(tetrahedra.nodes(member)))
                .filter(|ratio| ratio.is_finite())
                .fold(limit, f64::max)
        });
        if gain > 0.01
            && kept
            && tetrahedra.has_no_short_edge(points, &cavity, point, shortest)
            && faces.iter().all(|face| {
                ratio_cap.is_none_or(|cap| ratio_of(face.1).is_finite() && ratio_of(face.1) <= cap)
            })
            && faces
                .iter()
                .all(|face| radius(face.1).is_finite() && radius(face.1) <= cap)
            && best.as_ref().is_none_or(|best| gain > best.0)
        {
            let mut members = cavity.clone();
            members.sort_unstable();
            best = Some((gain, members));
        }
        let next = faces
            .iter()
            .filter(|face| {
                face.2
                    .is_some_and(|across| tetrahedra.way(points, &[slot, across]) == Some(way))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .and_then(|face| face.2);
        match next {
            Some(across) if cavity.len() < 40 => cavity.push(across),
            _ => return best,
        }
    }
}

#[test]
fn the_cavity_around_a_point_is_the_best_of_those_grown_from_the_tetrahedron() {
    let (mut found, mut under_the_seed, mut bitten, mut stretched) = (0, 0, 0, 0);
    for seed in 1..=3 {
        let mesh = delaunay_mesh(seed);
        let points = mesh.coordinates();
        let tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
        let angles: Vec<Quantity<Angle>> = tetrahedra
            .slots()
            .map(|slot| smallest_of(tetrahedra.nodes(slot).map(|node| &points[node])))
            .collect();
        let shortest = tetrahedra.shortest_edge(points, tetrahedra.slots());
        let limits = [
            (f64::INFINITY, None),
            (0.0, None),
            (f64::INFINITY, Some(0.0)),
        ];
        for slot in tetrahedra.slots().step_by(4) {
            let corners = tetrahedra.nodes(slot).map(|node| &points[node]);
            let point = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
            let way = tetrahedra.way(points, &[slot]).unwrap();
            let mut outcomes = Vec::new();
            for (limit, ratio) in limits {
                let expected = best_cavity(&tetrahedra, points, slot, &point, limit, ratio);
                outcomes.push(expected.as_ref().map(|best| best.1.clone()));
                let grown = tetrahedra.grow(
                    points,
                    &angles,
                    slot,
                    point.clone(),
                    way,
                    Limits {
                        shortest,
                        bounds: Bounds {
                            size: Length::meters(limit),
                            ratio,
                        },
                    },
                );
                match (grown, expected) {
                    (None, None) => {}
                    (Some(grown), Some((gain, members))) => {
                        found += 1;
                        let mut old = grown.old.clone();
                        old.sort_unstable();
                        assert_eq!(old, members, "seed {seed}, slot {slot}");
                        assert!((grown.gain.in_degrees() - gain).abs() < 1e-7);
                        let worst = grown
                            .old
                            .iter()
                            .map(|&member| angles[member])
                            .fold(Angle::radians(f64::INFINITY), Quantity::min);
                        under_the_seed += usize::from(worst + grown.gain < angles[slot]);
                    }
                    (grown, expected) => panic!(
                        "seed {seed}, slot {slot}: {} against {}",
                        grown.is_some(),
                        expected.is_some()
                    ),
                }
            }
            bitten += usize::from(outcomes[0] != outcomes[1]);
            stretched += usize::from(outcomes[0] != outcomes[2]);
        }
    }
    assert!(bitten > 3 && bitten < found, "{bitten} of {found}");
    assert!(stretched > 3 && stretched < found, "{stretched} of {found}");
    assert!(
        found > 20 && under_the_seed > 0,
        "{found} and {under_the_seed}"
    );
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
fn nodes_are_put_in_without_making_a_tetrahedron_larger_than_the_largest_the_mesh_had() {
    let largest = |mesh: &Mesh<3>| {
        Tetrahedra::from_mesh(mesh)
            .unwrap()
            .largest_circumradius(mesh.coordinates())
            .value()
    };
    let mut mesh = ball_mesh();
    let before = largest(&mesh);
    assert!(mesh.insert_vertices(degrees(20.0)).unwrap().inserted > 0);
    assert!(largest(&mesh) <= before * (1.0 + 1e-12));
    let free = ball_mesh();
    let mut tetrahedra = Tetrahedra::from_mesh(&free).unwrap();
    let mut points = free.coordinates().clone();
    tetrahedra.insert(
        &mut points,
        degrees(20.0),
        Bounds::size(Length::meters(f64::INFINITY)),
    );
    assert!(tetrahedra.largest_circumradius(&points).value() > 1.05 * before);
}
