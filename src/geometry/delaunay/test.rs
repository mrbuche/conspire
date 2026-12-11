use super::{Delaunay, DelaunayError, INFINITE, Predicates, face};
use crate::geometry::{Coordinates, predicates::test::Lcg};
use core::{array::from_fn, cmp::Ordering};

fn coordinates<const D: usize>(points: &[[f64; D]]) -> Coordinates<D> {
    points.iter().map(|&point| point.into()).collect()
}

fn check<const D: usize>(delaunay: &Delaunay<D>)
where
    Delaunay<D>: Predicates<D>,
{
    (0..delaunay.len()).for_each(|index| {
        let nodes = delaunay.nodes(index);
        (0..=D).for_each(|slot| {
            let neighbor = delaunay.neighbors(index)[slot];
            let back = delaunay
                .neighbors(neighbor)
                .iter()
                .position(|&other| other == index)
                .unwrap();
            assert_eq!(face(nodes, slot), face(delaunay.nodes(neighbor), back));
        });
        if let Some(slot) = delaunay.infinite(index) {
            let inner = delaunay.neighbors(index)[slot];
            assert!(delaunay.infinite(inner).is_none());
            let &opposite = delaunay
                .nodes(inner)
                .iter()
                .find(|node| !nodes.contains(node))
                .unwrap();
            assert_eq!(
                delaunay.orientation(index, slot, &delaunay.points[opposite]),
                Ordering::Less
            );
        } else {
            assert_eq!(
                Delaunay::<D>::orient(|slot| &delaunay.points[nodes[slot]]),
                Ordering::Greater
            );
        }
    })
}

const CELLS: i64 = 4;

fn lattice<const D: usize>() -> (Vec<[i64; D]>, Vec<usize>) {
    let side = CELLS + 1;
    let node = |point: [i64; D]| point.iter().fold(0, |node, &x| node * side + x) as usize;
    let digits = |mut number: i64, base: i64| {
        let mut point = [0; D];
        point.iter_mut().rev().for_each(|x| {
            *x = number % base;
            number /= base
        });
        point
    };
    let points = (0..side.pow(D as u32))
        .map(|number| digits(number, side))
        .collect();
    let paths: Vec<[i64; D]> = (0..(D as i64).pow(D as u32))
        .map(|number| digits(number, D as i64))
        .filter(|path| (0..D as i64).all(|axis| path.contains(&axis)))
        .collect();
    let mut nodes = Vec::new();
    (0..CELLS.pow(D as u32)).for_each(|cell| {
        paths.iter().for_each(|path| {
            let mut corner = digits(cell, CELLS);
            nodes.push(node(corner));
            path.iter().for_each(|&axis| {
                corner[axis as usize] += 1;
                nodes.push(node(corner));
            })
        })
    });
    (points, nodes)
}

fn determinant<const D: usize>(points: &[[i64; D]]) -> i64 {
    let last = points[D];
    let edges: Vec<[i64; D]> = (0..D)
        .map(|i| from_fn(|axis| points[i][axis] - last[axis]))
        .collect();
    match D {
        2 => edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0],
        3 => {
            let [u, v, w] = [0, 1, 2].map(|i| edges[i]);
            u[0] * (v[1] * w[2] - v[2] * w[1])
                + u[1] * (v[2] * w[0] - v[0] * w[2])
                + u[2] * (v[0] * w[1] - v[1] * w[0])
        }
        _ => unreachable!(),
    }
}

fn walking<const D: usize>()
where
    Delaunay<D>: Predicates<D>,
{
    let (lattice, mut nodes) = lattice::<D>();
    let points = coordinates(
        &lattice
            .iter()
            .map(|point| point.map(|x| x as f64))
            .collect::<Vec<_>>(),
    );
    nodes.chunks_exact_mut(D + 1).for_each(|simplex| {
        if Delaunay::<D>::orient(|slot| &points[simplex[slot]]) == Ordering::Less {
            simplex.swap(1, 2)
        }
    });
    let delaunay = Delaunay::from_simplices(points, nodes);
    check(&delaunay);
    let quarters: Vec<[i64; D]> = lattice.iter().map(|point| point.map(|x| 4 * x)).collect();
    let mut random = Lcg(7);
    let mut inside = 0;
    (0..4000).for_each(|_| {
        let query: [i64; D] = from_fn(|_| (random.bits() % (6 * CELLS as u64 + 1)) as i64 - 4);
        let point = query.map(|x| x as f64 / 4.0).into();
        let start = (random.bits() % delaunay.len() as u64) as usize;
        let found = delaunay.locate(&point, start);
        let side = |slot: usize| {
            let corners: Vec<[i64; D]> = delaunay
                .nodes(found)
                .iter()
                .enumerate()
                .map(
                    |(other, &node)| {
                        if other == slot { query } else { quarters[node] }
                    },
                )
                .collect();
            determinant(&corners)
        };
        match delaunay.infinite(found) {
            None => {
                inside += 1;
                (0..=D).for_each(|slot| assert!(side(slot) >= 0))
            }
            Some(slot) => assert!(side(slot) > 0),
        }
        assert_eq!(
            delaunay.infinite(found).is_none(),
            query.iter().all(|x| (0..=4 * CELLS).contains(x))
        )
    });
    assert!(inside > 500)
}

fn surrounded<const D: usize>(corners: &[[f64; D]])
where
    Delaunay<D>: Predicates<D>,
{
    let mut mirrored = corners.to_vec();
    mirrored.swap(1, 2);
    [corners.to_vec(), mirrored].iter().for_each(|corners| {
        let delaunay = Delaunay::new(coordinates(corners)).unwrap();
        assert_eq!(delaunay.len(), D + 2);
        assert_eq!(
            (0..delaunay.len())
                .filter(|&simplex| delaunay.nodes(simplex).contains(&INFINITE))
                .count(),
            D + 1
        );
        check(&delaunay)
    })
}

#[test]
fn the_first_triangle_is_surrounded_by_three_infinite_ones() {
    surrounded(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
}

#[test]
fn the_first_tetrahedron_is_surrounded_by_four_infinite_ones() {
    surrounded(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
}

#[test]
fn repeated_and_collinear_points_are_passed_over_for_the_first_triangle() {
    let delaunay = Delaunay::new(coordinates(&[
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [0.0, 1.0],
    ]))
    .unwrap();
    let mut nodes = delaunay.nodes(0).to_vec();
    nodes.sort_unstable();
    assert_eq!(nodes, [0, 2, 4]);
    check(&delaunay)
}

#[test]
fn repeated_collinear_and_coplanar_points_are_passed_over_for_the_first_tetrahedron() {
    let delaunay = Delaunay::new(coordinates(&[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();
    let mut nodes = delaunay.nodes(0).to_vec();
    nodes.sort_unstable();
    assert_eq!(nodes, [0, 2, 4, 6]);
    check(&delaunay)
}

#[test]
fn points_on_one_line_have_no_triangulation() {
    let flat: [&[[f64; 2]]; 3] = [
        &[[0.0, 0.0], [1.0, 0.0]],
        &[[1.0, 1.0]; 4],
        &[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
    ];
    flat.iter().for_each(|points| {
        assert_eq!(
            Delaunay::new(coordinates(points)).err(),
            Some(DelaunayError::Flat)
        )
    })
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
            Some(DelaunayError::Flat)
        )
    })
}

#[test]
fn walking_finds_the_triangle_holding_a_point_or_the_hull_edge_it_is_beyond() {
    walking::<2>()
}

#[test]
fn walking_finds_the_tetrahedron_holding_a_point_or_the_hull_face_it_is_beyond() {
    walking::<3>()
}
