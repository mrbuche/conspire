use crate::{
    geometry::{
        Coordinate, Coordinates,
        grid::Voxels,
        mesh::{Connectivity, Mesh},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};
use core::{array::from_fn, f64::consts::PI};
use std::collections::HashMap;

const N: usize = 40;

fn grid(n: usize, slit: bool, place: impl Fn(f64, f64) -> [f64; 3]) -> Mesh<3> {
    let h = 1.0 / n as f64;
    let mut duplicate = HashMap::new();
    let mut points: Vec<[f64; 2]> = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| [i as f64 * h, j as f64 * h]))
        .collect();
    if slit {
        for i in n / 2 + 1..=n {
            duplicate.insert(i, points.len());
            points.push([i as f64 * h, 0.5]);
        }
    }
    let corner = |i: usize, j: usize, upper: bool| {
        if upper && j == n / 2 {
            duplicate.get(&i).copied().unwrap_or(j * (n + 1) + i)
        } else {
            j * (n + 1) + i
        }
    };
    let triangles: Vec<[usize; 3]> = (0..n)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .flat_map(|(i, j)| {
            let upper = j >= n / 2;
            let [a, b, c, d] = [
                corner(i, j, upper),
                corner(i + 1, j, upper),
                corner(i + 1, j + 1, upper),
                corner(i, j + 1, upper),
            ];
            [[a, b, c], [a, c, d]]
        })
        .collect();
    let coordinates = points
        .iter()
        .map(|p| Coordinate::from(place(p[0], p[1])))
        .collect();
    (
        vec![Connectivity::Triangular(triangles.into())],
        coordinates,
    )
        .into()
}

fn flat(n: usize, slit: bool) -> Mesh<3> {
    grid(n, slit, |x, y| [x, y, 0.0])
}

fn distance(mesh: &Mesh<3>, a: usize, b: usize) -> Quantity<Length> {
    (&mesh.coordinates()[a] - &mesh.coordinates()[b]).norm()
}

fn nearest(mesh: &Mesh<3>, target: [f64; 3]) -> usize {
    let target = Coordinate::from(target);
    let from_target = |node: usize| (&mesh.coordinates()[node] - &target).norm().value();
    (0..mesh.number_of_nodes())
        .min_by(|&a, &b| from_target(a).total_cmp(&from_target(b)))
        .unwrap()
}

fn relative_error(value: Quantity<Length>, exact: Quantity<Length>) -> f64 {
    (value - exact).abs().ratio(exact).value()
}

fn worst_relative_error(
    mesh: &Mesh<3>,
    source: usize,
    distances: &[(usize, Quantity<Length>)],
) -> f64 {
    let h = 1.0 / N as f64;
    distances
        .iter()
        .filter_map(|&(node, d)| {
            let exact = distance(mesh, node, source);
            (exact > Quantity::new(6.0 * h)).then(|| relative_error(d, exact))
        })
        .fold(0.0, f64::max)
}

#[test]
fn flat_square_matches_euclidean() {
    let mesh = flat(N, false);
    let source = nearest(&mesh, [0.5, 0.5, 0.0]);
    let distances = mesh.geodesic_distances(source).unwrap();
    assert_eq!(distances[source], Quantity::new(0.0));
    let pairs: Vec<_> = distances.into_iter().enumerate().collect();
    let worst = worst_relative_error(&mesh, source, &pairs);
    assert!(worst < 0.08, "worst relative error {worst}");
}

#[test]
fn tilted_plane_matches_euclidean() {
    let (c, s) = (0.6f64.cos(), 0.6f64.sin());
    let mesh = grid(N, false, |x, y| [x + 1.0, c * y - 2.0, s * y + 3.0]);
    let source = nearest(&mesh, [1.5, c * 0.5 - 2.0, s * 0.5 + 3.0]);
    let pairs: Vec<_> = mesh
        .geodesic_distances(source)
        .unwrap()
        .into_iter()
        .enumerate()
        .collect();
    let worst = worst_relative_error(&mesh, source, &pairs);
    assert!(worst < 0.08, "worst relative error {worst}");
}

#[test]
fn wraps_around_a_slit() {
    let mesh = flat(N, true);
    let source = nearest(&mesh, [0.75, 0.6, 0.0]);
    let across = nearest(&mesh, [0.75, 0.4, 0.0]);
    let d = mesh.geodesic_distances(source).unwrap();
    let euclidean = distance(&mesh, across, source);
    let expected = Quantity::<Length>::new(2.0 * 0.25f64.hypot(0.1));
    assert!(euclidean < Quantity::new(0.25));
    assert!(d[across] > expected * 0.8, "{} vs {expected}", d[across]);
    assert!(d[across] < expected * 1.2, "{} vs {expected}", d[across]);
}

fn exactly(a: f64, b: f64) -> Result<(), AssertionError> {
    Assert {
        abs_tol: 1e-9,
        rel_tol: 1e-9,
        ..Default::default()
    }
    .eq_within_tols(a, &b)
}

#[test]
fn follows_a_curved_surface() -> Result<(), AssertionError> {
    let mesh = grid(N, false, |t, z| {
        let angle = PI * t;
        [angle.cos(), angle.sin(), z]
    });
    let source = nearest(&mesh, [1.0, 0.0, 0.5]);
    let opposite = nearest(&mesh, [-1.0, 0.0, 0.5]);
    let d = mesh.geodesic_distances(source).unwrap();
    exactly(distance(&mesh, source, opposite).value(), 2.0)?;
    let arc = Quantity::<Length>::new(PI);
    assert!(
        relative_error(d[opposite], arc) < 0.1,
        "{} vs arc {arc}",
        d[opposite]
    );
    Ok(())
}

#[test]
fn subset_of_elements() {
    let mesh = flat(N, false);
    let source = nearest(&mesh, [0.5, 0.5, 0.0]);
    let triangles: Vec<[usize; 3]> = mesh
        .iter()
        .flat_map(|block| block.iter().map(|e| [e[0], e[1], e[2]]))
        .collect();
    let elements: Vec<usize> = (0..triangles.len())
        .filter(|&e| {
            triangles[e]
                .iter()
                .all(|&node| distance(&mesh, node, source) < Quantity::new(0.3))
        })
        .collect();
    let distances = mesh
        .simplices()
        .unwrap()
        .geodesic_distances_among(source, &elements)
        .unwrap();
    assert!(distances.len() < mesh.number_of_nodes());
    assert!(distances.windows(2).all(|w| w[0].0 < w[1].0));
    let worst = worst_relative_error(&mesh, source, &distances);
    assert!(worst < 0.08, "worst relative error {worst}");
}

#[test]
fn unreached_nodes_are_infinitely_far() {
    let mut coordinates: Vec<Coordinate<3>> = (0..3)
        .map(|k| Coordinate::from([k as f64, (k % 2) as f64, 0.0]))
        .collect();
    coordinates.push(Coordinate::from([5.0, 5.0, 5.0]));
    let mesh = Mesh::from((
        vec![Connectivity::Triangular(vec![[0usize, 1, 2]].into())],
        Coordinates::from_iter(coordinates),
    ));
    let d = mesh.geodesic_distances(0).unwrap();
    assert_eq!(d[0], Quantity::new(0.0));
    assert!(d[1].value().is_finite() && d[2].value().is_finite());
    assert_eq!(d[3], Quantity::new(f64::INFINITY));
}

#[test]
fn errors() {
    let mesh = flat(4, false);
    assert!(
        mesh.simplices()
            .unwrap()
            .geodesic_distances_among(0, &[])
            .is_err()
    );
    let far = mesh.number_of_nodes() - 1;
    assert_eq!(
        mesh.simplices()
            .unwrap()
            .geodesic_distances_among(far, &[0])
            .unwrap_err(),
        "source node is not in the elements"
    );
    let hexahedron = Mesh::from_voxels(Voxels::new(vec![1u8], [1, 1, 1]), None);
    assert_eq!(
        hexahedron.geodesic_distances(0).unwrap_err(),
        "geodesic distances require a triangular or tetrahedral mesh"
    );
}

fn tetrahedra(n: usize, keep: impl Fn([f64; 3]) -> bool) -> Mesh<3> {
    let h = 1.0 / n as f64;
    let node = |i: usize, j: usize, k: usize| (k * (n + 1) + j) * (n + 1) + i;
    let coordinates = (0..=n)
        .flat_map(|k| {
            (0..=n).flat_map(move |j| {
                (0..=n).map(move |i| Coordinate::from([i as f64 * h, j as f64 * h, k as f64 * h]))
            })
        })
        .collect();
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let tetrahedra: Vec<[usize; 4]> = (0..n)
        .flat_map(|k| (0..n).flat_map(move |j| (0..n).map(move |i| [i, j, k])))
        .flat_map(|cell| orders.map(|order| (cell, order)))
        .map(|(cell, order)| {
            let mut corner = cell;
            let mut nodes = [node(corner[0], corner[1], corner[2]); 4];
            let mut points = [[0.0; 3]; 4];
            points[0] = corner.map(|c| c as f64 * h);
            for (step, axis) in order.into_iter().enumerate() {
                corner[axis] += 1;
                nodes[step + 1] = node(corner[0], corner[1], corner[2]);
                points[step + 1] = corner.map(|c| c as f64 * h);
            }
            (nodes, points)
        })
        .filter(|(_, points)| keep(from_fn(|k| points.iter().map(|p| p[k]).sum::<f64>() / 4.0)))
        .map(|(nodes, _)| nodes)
        .collect();
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        coordinates,
    )
        .into()
}

fn box_error(n: usize) -> f64 {
    let mesh = tetrahedra(n, |_| true);
    let source = nearest(&mesh, [0.5, 0.5, 0.5]);
    let d = mesh.geodesic_distances(source).unwrap();
    assert_eq!(d[source], Quantity::new(0.0));
    (0..mesh.number_of_nodes())
        .filter_map(|node| {
            let exact = distance(&mesh, node, source);
            (exact > Quantity::new(0.3)).then(|| relative_error(d[node], exact))
        })
        .fold(0.0, f64::max)
}

#[test]
fn tetrahedral_box_converges_to_euclidean() {
    let (coarse, fine) = (box_error(8), box_error(16));
    assert!(fine < coarse, "{fine} not below {coarse}");
    assert!(fine < 0.15, "worst relative error {fine}");
}

fn wall_distance(n: usize) -> Quantity<Length> {
    let mesh = tetrahedra(n, |c| !((0.4..0.6).contains(&c[0]) && c[1] < 0.7));
    let source = nearest(&mesh, [0.25, 0.2, 0.5]);
    let across = nearest(&mesh, [0.75, 0.2, 0.5]);
    exactly(distance(&mesh, across, source).value(), 0.5).expect("the nodes are half a unit apart");
    mesh.geodesic_distances(source).unwrap()[across]
}

#[test]
fn tetrahedra_wrap_around_a_wall() {
    let expected = Quantity::<Length>::new(2.0 * 0.15f64.hypot(0.5) + 0.2);
    let (coarse, fine) = (wall_distance(12), wall_distance(16));
    assert!(fine < coarse, "{fine} not below {coarse}");
    assert!(fine > expected * 0.85, "{fine} vs {expected}");
    assert!(fine < expected * 1.2, "{fine} vs {expected}");
}
