use super::{Delaunay, DelaunayError, INFINITE, face};
use crate::geometry::{
    Coordinates,
    predicates::{orient3d, test::Lcg},
};
use core::{array::from_fn, cmp::Ordering};

fn coordinates(points: &[[f64; 3]]) -> Coordinates<3> {
    points.iter().map(|&point| point.into()).collect()
}

fn check(delaunay: &Delaunay) {
    delaunay
        .tetrahedra
        .iter()
        .enumerate()
        .for_each(|(index, tetrahedron)| {
            (0..4).for_each(|slot| {
                let neighbor = &delaunay.tetrahedra[tetrahedron.neighbors[slot]];
                let back = neighbor
                    .neighbors
                    .iter()
                    .position(|&other| other == index)
                    .unwrap();
                assert_eq!(face(tetrahedron.nodes, slot), face(neighbor.nodes, back));
            });
            if let Some(slot) = tetrahedron.infinite() {
                let inner = &delaunay.tetrahedra[tetrahedron.neighbors[slot]];
                assert!(inner.infinite().is_none());
                let opposite = inner
                    .nodes
                    .iter()
                    .find(|node| !tetrahedron.nodes.contains(node))
                    .unwrap();
                assert_eq!(
                    delaunay.orientation(tetrahedron.nodes, slot, &delaunay.points[*opposite]),
                    Ordering::Less
                );
            } else {
                let [a, b, c, d] = tetrahedron.nodes.map(|node| &delaunay.points[node]);
                assert_eq!(orient3d(a, b, c, d), Ordering::Greater);
            }
        })
}

const CELLS: i64 = 4;

fn lattice() -> (Vec<[i64; 3]>, Vec<[usize; 4]>) {
    let node = |[i, j, k]: [i64; 3]| ((i * (CELLS + 1) + j) * (CELLS + 1) + k) as usize;
    let points = (0..=CELLS)
        .flat_map(|i| (0..=CELLS).flat_map(move |j| (0..=CELLS).map(move |k| [i, j, k])))
        .collect();
    let paths = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut tetrahedra = Vec::new();
    (0..CELLS).for_each(|i| {
        (0..CELLS).for_each(|j| {
            (0..CELLS).for_each(|k| {
                paths.iter().for_each(|path| {
                    let mut corner = [i, j, k];
                    let mut nodes = [node(corner); 4];
                    path.iter().enumerate().for_each(|(step, &axis)| {
                        corner[axis] += 1;
                        nodes[step + 1] = node(corner);
                    });
                    tetrahedra.push(nodes)
                })
            })
        })
    });
    (points, tetrahedra)
}

fn determinant(a: [i64; 3], b: [i64; 3], c: [i64; 3], d: [i64; 3]) -> i64 {
    let [u, v, w] = [a, b, c].map(|p| from_fn::<_, 3, _>(|axis| p[axis] - d[axis]));
    u[0] * (v[1] * w[2] - v[2] * w[1])
        + u[1] * (v[2] * w[0] - v[0] * w[2])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

#[test]
fn the_first_tetrahedron_is_surrounded_by_four_infinite_ones() {
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mirrored = [corners[0], corners[2], corners[1], corners[3]];
    [corners, mirrored].iter().for_each(|corners| {
        let points = coordinates(corners);
        let delaunay = Delaunay::new(points).unwrap();
        assert_eq!(delaunay.tetrahedra.len(), 5);
        assert_eq!(
            delaunay
                .tetrahedra
                .iter()
                .filter(|tetrahedron| tetrahedron.nodes.contains(&INFINITE))
                .count(),
            4
        );
        check(&delaunay)
    })
}

#[test]
fn repeated_collinear_and_coplanar_points_are_passed_over_for_the_first_tetrahedron() {
    let points = coordinates(&[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    let delaunay = Delaunay::new(points).unwrap();
    let mut nodes = delaunay.tetrahedra[0].nodes;
    nodes.sort_unstable();
    assert_eq!(nodes, [0, 2, 4, 6]);
    check(&delaunay)
}

#[test]
fn points_in_one_plane_have_no_tetrahedralization() {
    let flat: [&[[f64; 3]]; 4] = [
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[[1.0, 1.0, 1.0]; 5],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
        ],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
        ],
    ];
    flat.iter().for_each(|points| {
        assert_eq!(
            Delaunay::new(coordinates(points)).err(),
            Some(DelaunayError::Coplanar)
        )
    })
}

#[test]
fn walking_finds_the_tetrahedron_holding_a_point_or_the_hull_face_it_is_beyond() {
    let (lattice, tetrahedra) = lattice();
    let points = coordinates(
        &lattice
            .iter()
            .map(|point| point.map(|x| x as f64))
            .collect::<Vec<_>>(),
    );
    let tetrahedra = tetrahedra
        .into_iter()
        .map(
            |[a, b, c, d]| match orient3d(&points[a], &points[b], &points[c], &points[d]) {
                Ordering::Greater => [a, b, c, d],
                _ => [a, c, b, d],
            },
        )
        .collect();
    let delaunay = Delaunay::from_tetrahedra(points, tetrahedra);
    check(&delaunay);
    let quarters: Vec<[i64; 3]> = lattice.iter().map(|point| point.map(|x| 4 * x)).collect();
    let mut random = Lcg(7);
    let mut inside = 0;
    (0..4000).for_each(|_| {
        let query: [i64; 3] = from_fn(|_| (random.bits() % (6 * CELLS as u64 + 1)) as i64 - 4);
        let point = query.map(|x| x as f64 / 4.0).into();
        let start = (random.bits() % delaunay.tetrahedra.len() as u64) as usize;
        let found = &delaunay.tetrahedra[delaunay.locate(&point, start)];
        let side = |slot: usize| {
            let [a, b, c, d] = from_fn(|other| {
                if other == slot {
                    query
                } else {
                    quarters[found.nodes[other]]
                }
            });
            determinant(a, b, c, d)
        };
        match found.infinite() {
            None => {
                inside += 1;
                (0..4).for_each(|slot| assert!(side(slot) >= 0))
            }
            Some(slot) => assert!(side(slot) > 0),
        }
        assert_eq!(
            found.infinite().is_none(),
            query.iter().all(|x| (0..=4 * CELLS).contains(x))
        )
    });
    assert!(inside > 500)
}
