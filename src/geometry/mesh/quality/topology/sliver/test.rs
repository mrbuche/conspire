use super::super::adjacency::Tetrahedra;
use crate::{
    geometry::{
        Coordinates,
        delaunay::Delaunay,
        mesh::{Connectivity, Mesh, SideSet, SideSets},
        predicates::test::Lcg,
    },
    hash::FxHashSet,
    math::{Quantity, Tensor},
    units::{Angle, Length},
};
use alloc::collections::BTreeMap;
use core::array::from_fn;

const FLAT: [usize; 4] = [0, 1, 2, 3];

fn points(height: f64) -> Vec<[f64; 3]> {
    vec![
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, height],
        [-1.0, 0.0, height],
        [0.0, 0.0, -1.0],
    ]
}

fn tetrahedra() -> Vec<[usize; 4]> {
    vec![FLAT, [0, 1, 2, 4], [0, 1, 3, 4]]
}

fn mesh_of(tetrahedra: Vec<[usize; 4]>, points: Vec<[f64; 3]>) -> Mesh<3> {
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        points.into(),
    )
        .into()
}

fn elements(mesh: &Mesh<3>) -> Vec<[usize; 4]> {
    mesh.iter()
        .flat_map(|block| match block {
            Connectivity::Tetrahedral(block) => block.iter().copied().collect::<Vec<_>>(),
            _ => panic!("not tetrahedra"),
        })
        .collect()
}

fn volume(mesh: &Mesh<3>) -> f64 {
    let points: Vec<[f64; 3]> = mesh
        .coordinates()
        .iter()
        .map(|point| from_fn(|axis| point[axis].value()))
        .collect();
    elements(mesh)
        .into_iter()
        .map(|nodes| {
            let [a, b, c, d] = nodes.map(|node| points[node]);
            let [u, v, w] =
                [b, c, d].map(|point| from_fn::<f64, 3, _>(|axis| point[axis] - a[axis]));
            (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
                + u[2] * (v[0] * w[1] - v[1] * w[0]))
                .abs()
                / 6.0
        })
        .sum()
}

fn surface(mesh: &Mesh<3>) -> (bool, isize) {
    let mut faces = BTreeMap::<[usize; 3], usize>::new();
    for nodes in elements(mesh) {
        for skip in 0..4 {
            let mut face: Vec<usize> = (0..4).filter(|&i| i != skip).map(|i| nodes[i]).collect();
            face.sort_unstable();
            *faces.entry([face[0], face[1], face[2]]).or_default() += 1;
        }
    }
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
    let mut nodes: Vec<usize> = outer.iter().flatten().copied().collect();
    nodes.sort_unstable();
    nodes.dedup();
    (
        edges.values().all(|&number| number == 2),
        nodes.len() as isize - edges.len() as isize + outer.len() as isize,
    )
}

fn length(value: f64) -> Quantity<Length> {
    Length::meters(value)
}

fn degrees(value: f64) -> Quantity<Angle> {
    Angle::degrees(value)
}

fn removed(mesh: &mut Mesh<3>, tolerance: f64, below: f64) -> usize {
    mesh.remove_surface_slivers(length(tolerance), degrees(below))
        .unwrap()
        .removed
}

#[test]
fn a_flat_tetrahedron_on_the_surface_is_taken_out_and_the_surface_goes_across_its_other_faces() {
    let mut mesh = mesh_of(tetrahedra(), points(0.1));
    let (size, coordinates) = (volume(&mesh), mesh.coordinates().clone());
    let flat = volume(&mesh_of(vec![FLAT], points(0.1)));
    let before = mesh.minimum_dihedral_angles().unwrap()[0];
    assert_eq!(surface(&mesh), (true, 2));
    let report = mesh
        .remove_surface_slivers(length(0.2), degrees(20.0))
        .unwrap();
    assert_eq!(report.removed, 1);
    assert!((report.moved.value() - 0.1).abs() < 1e-12);
    assert_eq!(report.before, before);
    assert!(report.after > report.before);
    assert_eq!(elements(&mesh), vec![[0, 1, 2, 4], [0, 1, 3, 4]]);
    assert_eq!(mesh.coordinates(), &coordinates);
    assert!((size - flat - volume(&mesh)).abs() < 1e-12);
    assert_eq!(surface(&mesh), (true, 2));
    assert_eq!(removed(&mut mesh, 10.0, 180.0), 0);
}

#[test]
fn it_is_left_if_the_surface_would_move_too_far_or_it_is_not_flat_enough() {
    let mut mesh = mesh_of(tetrahedra(), points(0.1));
    let angle = mesh.minimum_dihedral_angles().unwrap()[0].in_degrees();
    assert_eq!(removed(&mut mesh, 0.099, 20.0), 0);
    assert_eq!(removed(&mut mesh, 0.101, angle - 0.1), 0);
    assert_eq!(removed(&mut mesh, 0.101, angle + 0.1), 1);
}

#[test]
fn it_is_left_unless_two_of_its_faces_are_on_the_surface() {
    let mut three = mesh_of(vec![FLAT, [0, 1, 2, 4]], points(0.1));
    assert_eq!(removed(&mut three, 1.0, 180.0), 0);
    let mut points = points(0.1);
    points.push([0.0, -0.3, 1.0]);
    let mut one = mesh_of(vec![FLAT, [0, 1, 2, 4], [0, 1, 3, 4], [1, 2, 3, 5]], points);
    assert_eq!(removed(&mut one, 1.0, 20.0), 0);
    assert_eq!(elements(&one).len(), 4);
}

#[test]
fn it_is_left_if_the_edge_that_would_be_on_the_surface_already_is() {
    let mut points = points(0.1);
    points[4] = [0.3, 0.0, -1.0];
    points.push([-0.3, 0.0, -1.0]);
    let mut mesh = mesh_of(vec![FLAT, [0, 1, 2, 4], [0, 1, 3, 5]], points);
    assert_eq!(removed(&mut mesh, 1.0, 20.0), 0);
}

#[test]
fn it_is_left_if_the_edges_do_not_cross_as_the_diagonals_of_a_quadrilateral() {
    for moved in [
        [(2, [1.0, 3.0, 0.1]), (3, [-1.0, 3.0, 0.1])],
        [(0, [3.0, 1.0, 0.0]), (1, [3.0, -1.0, 0.0])],
    ] {
        let mut points = points(0.1);
        moved.into_iter().for_each(|(node, to)| points[node] = to);
        let mut mesh = mesh_of(tetrahedra(), points);
        assert_eq!(removed(&mut mesh, 100.0, 180.0), 0);
    }
}

#[test]
fn a_tetrahedron_that_a_side_set_names_is_left_and_other_side_sets_follow_their_elements() {
    let mut frozen = mesh_of(tetrahedra(), points(0.1));
    frozen.set_side_sets(SideSets::from(vec![SideSet::new(vec![(0, 0)])]));
    assert_eq!(removed(&mut frozen, 1.0, 20.0), 0);
    let mut named = mesh_of(tetrahedra(), points(0.1));
    named.set_side_sets(SideSets::from(vec![SideSet::new(vec![(2, 0)])]));
    assert_eq!(removed(&mut named, 1.0, 20.0), 1);
    let sides = named.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(sides, vec![(1, 0)]);
    assert_eq!(elements(&named)[1], [0, 1, 3, 4]);
}

#[test]
fn it_is_left_if_the_tetrahedron_across_a_face_is_in_another_block() {
    let blocks = |split: bool| -> Mesh<3> {
        let connectivities = if split {
            vec![
                Connectivity::Tetrahedral(vec![tetrahedra()[0]].into()),
                Connectivity::Tetrahedral(tetrahedra()[1..].to_vec().into()),
            ]
        } else {
            vec![Connectivity::Tetrahedral(tetrahedra().into())]
        };
        (connectivities, points(0.1).into()).into()
    };
    assert_eq!(removed(&mut blocks(true), 1.0, 20.0), 0);
    assert_eq!(removed(&mut blocks(false), 1.0, 20.0), 1);
}

#[test]
fn the_labels_of_those_that_are_left_are_those_that_they_had() {
    let mut block = Connectivity::Tetrahedral(tetrahedra().into());
    block.label_elements(vec![4, 9, 2]);
    let mut mesh = Mesh::from((vec![block], points(0.1).into()));
    assert_eq!(removed(&mut mesh, 1.0, 20.0), 1);
    assert_eq!(mesh.connectivities()[0].element_labels(), Some(&[9, 2][..]));
}

fn two(shift: f64, heights: [f64; 2]) -> Mesh<3> {
    let mut all = points(heights[0]);
    all.extend(
        points(heights[1])
            .into_iter()
            .map(|[x, y, z]| [x + shift, y, z + heights[0] - heights[1]]),
    );
    let mut second: Vec<[usize; 4]> = tetrahedra()
        .into_iter()
        .map(|nodes| nodes.map(|node| node + 5))
        .collect();
    if shift == 2.0 {
        second
            .iter_mut()
            .flatten()
            .for_each(|node| *node = if *node == 8 { 2 } else { *node });
    }
    mesh_of([tetrahedra(), second].concat(), all)
}

#[test]
fn no_two_taken_out_share_a_node_and_the_worst_is_taken_first() {
    assert_eq!(removed(&mut two(5.0, [0.1, 0.1]), 1.0, 20.0), 2);
    assert_eq!(removed(&mut two(2.0, [0.1, 0.1]), 1.0, 20.0), 1);
    let mut mesh = two(2.0, [0.2, 0.1]);
    let report = mesh
        .remove_surface_slivers(length(1.0), degrees(40.0))
        .unwrap();
    assert_eq!(report.removed, 1);
    assert!(
        (report.moved.value() - 0.1).abs() < 1e-12,
        "{}",
        report.moved.value()
    );
}

#[test]
fn a_mesh_that_is_not_all_tetrahedra_is_refused() {
    let mut mesh = Mesh::from((
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    ));
    assert!(
        mesh.remove_surface_slivers(length(1.0), degrees(20.0))
            .is_err()
    );
}

#[test]
fn taking_them_out_of_a_delaunay_mesh_keeps_the_surface_closed_and_every_node() {
    let mut total = 0;
    for seed in 1..=4 {
        let mut random = Lcg(seed);
        let points: Vec<[f64; 3]> = (0..150).map(|_| from_fn(|_| random.unit())).collect();
        let delaunay = Delaunay::try_from(Coordinates::from(points.clone())).unwrap();
        let tetrahedra: Vec<[usize; 4]> = (0..delaunay.number_of_elements())
            .map(|element| from_fn(|slot| delaunay.element(element)[slot]))
            .collect();
        let mut mesh = mesh_of(tetrahedra, points);
        let (size, before) = (volume(&mesh), elements(&mesh));
        assert_eq!(surface(&mesh), (true, 2));
        let report = mesh
            .remove_surface_slivers(length(10.0), degrees(20.0))
            .unwrap();
        total += report.removed;
        let after = elements(&mesh);
        assert_eq!(after.len(), before.len() - report.removed, "seed {seed}");
        assert!(
            after.iter().all(|nodes| before.contains(nodes)),
            "seed {seed}"
        );
        assert_eq!(surface(&mesh), (true, 2), "seed {seed}");
        let mut used: Vec<usize> = after.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used.len(), 150, "seed {seed}");
        assert!(volume(&mesh) <= size, "seed {seed}");
        assert!(report.after >= report.before, "seed {seed}");
    }
    assert!(total > 10, "{total}");
}

#[test]
fn a_sliver_that_shares_a_node_with_one_taken_out_is_left_by_every_call_that_has_the_same_set() {
    let mesh = two(2.0, [0.1, 0.1]);
    let points = mesh.coordinates();
    let mut tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
    let angles = tetrahedra.angles(points);
    let mut take = |touched: &mut FxHashSet<usize>| {
        tetrahedra
            .remove_slivers(points, &angles, length(1.0), degrees(20.0), touched)
            .removed
    };
    let mut touched = FxHashSet::default();
    assert_eq!(take(&mut touched), 1);
    assert_eq!(take(&mut touched), 0);
    assert_eq!(take(&mut FxHashSet::default()), 1);
}
