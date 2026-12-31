use super::super::{adjacency::Tetrahedra, size::Bounds};
use crate::{
    geometry::{
        Coordinates,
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
fn the_labels_of_the_elements_are_all_different_after_nodes_are_put_in() {
    let mesh = delaunay_mesh(3);
    let tetrahedra = elements(&mesh);
    let number = tetrahedra.len();
    let mut block = Connectivity::Tetrahedral(tetrahedra.into());
    block.label_elements((0..number).collect());
    let mut labeled = Mesh::from((vec![block], mesh.coordinates().clone()));
    assert!(labeled.insert_vertices(degrees(20.0)).unwrap().inserted > 0);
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
fn a_mesh_that_is_not_all_tetrahedra_is_refused() {
    let mut mesh = Mesh::from((
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    ));
    assert!(mesh.insert_vertices(degrees(20.0)).is_err());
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
    let mut angles = tetrahedra.angles(&points);
    tetrahedra.insert(
        &mut points,
        &mut angles,
        degrees(20.0),
        Bounds::size(Length::meters(f64::INFINITY)),
    );
    assert!(tetrahedra.largest_circumradius(&points).value() > 1.05 * before);
}

#[test]
fn a_sliver_against_a_gently_curved_surface_is_taken_out_by_a_node_in_from_it() {
    let coordinates: Coordinates<3> = [
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, -0.02],
        [1.0, 0.0, -0.02],
        [0.0, 0.0, -3.0],
        [20.0, 0.0, 0.0],
        [30.0, 0.0, 0.0],
        [25.0, 8.0, 0.0],
        [25.0, 3.0, 8.0],
    ]
    .iter()
    .map(|&point| point.into())
    .collect();
    let mut mesh = Mesh::from((
        vec![Connectivity::Tetrahedral(
            vec![[0, 1, 3, 2], [0, 2, 3, 4], [1, 3, 2, 4], [5, 6, 7, 8]].into(),
        )],
        coordinates,
    ));
    let before = surface(&mesh);
    assert_eq!(under(&mesh, 5.0), 1);
    let report = mesh.insert_vertices(degrees(10.0)).unwrap();
    assert_eq!(report.inserted, 1);
    assert!(report.after > degrees(10.0), "{:?}", report.after);
    assert_eq!(surface(&mesh), before);
    let added = &mesh.coordinates()[9];
    assert!(added[2].value() < -0.5, "{added:?}");
}
