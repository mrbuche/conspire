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
    let nodes = Delaunay::<2>::first(&coordinates(&[
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
        [0.0, 1.0],
    ]))
    .unwrap();
    assert_eq!(nodes, [0, 2, 4]);
}

#[test]
fn repeated_collinear_and_coplanar_points_are_passed_over_for_the_first_tetrahedron() {
    let nodes = Delaunay::<3>::first(&coordinates(&[
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();
    assert_eq!(nodes, [0, 2, 4, 6]);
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

fn simplices<const D: usize>(delaunay: &Delaunay<D>) -> Vec<Vec<usize>>
where
    Delaunay<D>: Predicates<D>,
{
    let mut simplices: Vec<Vec<usize>> = (0..delaunay.len())
        .map(|simplex| {
            let mut nodes = delaunay.nodes(simplex).to_vec();
            nodes.sort_unstable();
            nodes
        })
        .collect();
    simplices.sort_unstable();
    simplices
}

fn triangulated<const D: usize>(points: &[[f64; D]], random: &mut Lcg) -> Delaunay<D>
where
    Delaunay<D>: Predicates<D>,
{
    let delaunay = Delaunay::new(coordinates(points)).unwrap();
    check(&delaunay);
    (0..points.len()).for_each(|node| {
        assert!(delaunay.nodes.contains(&node));
        (0..delaunay.len())
            .filter(|&simplex| !delaunay.nodes(simplex).contains(&node))
            .for_each(|simplex| assert!(!delaunay.conflicts(simplex, node, &delaunay.points[node])))
    });
    let mut order: Vec<usize> = (0..points.len()).collect();
    (1..order.len())
        .rev()
        .for_each(|i| order.swap(i, (random.bits() % (i as u64 + 1)) as usize));
    let shuffled = Delaunay::build(coordinates(points), order).unwrap();
    check(&shuffled);
    assert_eq!(simplices(&shuffled), simplices(&delaunay));
    delaunay
}

fn volume<const D: usize>(delaunay: &Delaunay<D>, points: &[[i64; D]]) -> i64
where
    Delaunay<D>: Predicates<D>,
{
    (0..delaunay.len())
        .filter(|&simplex| delaunay.infinite(simplex).is_none())
        .map(|simplex| {
            let corners: Vec<[i64; D]> = delaunay
                .nodes(simplex)
                .iter()
                .map(|&node| points[node])
                .collect();
            let determinant = determinant(&corners);
            assert!(determinant > 0);
            determinant
        })
        .sum()
}

fn floats<const D: usize>(points: &[[i64; D]]) -> Vec<[f64; D]> {
    points.iter().map(|point| point.map(|x| x as f64)).collect()
}

fn random_points<const D: usize>()
where
    Delaunay<D>: Predicates<D>,
{
    let mut random = Lcg(11);
    (0..20).for_each(|_| {
        let points: Vec<[f64; D]> = (0..60).map(|_| from_fn(|_| random.unit())).collect();
        triangulated(&points, &mut random);
    })
}

fn lattices<const D: usize>(factorial: i64)
where
    Delaunay<D>: Predicates<D>,
{
    let (points, _) = lattice::<D>();
    let delaunay = triangulated(&floats(&points), &mut Lcg(12));
    assert_eq!(volume(&delaunay, &points), factorial * CELLS.pow(D as u32));
}

#[test]
fn random_points_in_the_plane_are_triangulated() {
    random_points::<2>()
}

#[test]
fn random_points_in_space_are_triangulated() {
    random_points::<3>()
}

#[test]
fn a_square_lattice_is_triangulated_with_no_gap_or_overlap() {
    lattices::<2>(2)
}

#[test]
fn a_cubic_lattice_is_triangulated_with_no_gap_or_overlap() {
    lattices::<3>(6)
}

#[test]
fn points_that_are_all_cocircular_are_triangulated() {
    let points: Vec<[i64; 2]> = (-25..=25)
        .flat_map(|x| (-25..=25).map(move |y| [x, y]))
        .filter(|[x, y]| x * x + y * y == 625)
        .collect();
    assert_eq!(points.len(), 20);
    let delaunay = triangulated(&floats(&points), &mut Lcg(13));
    assert_eq!(
        (0..delaunay.len())
            .filter(|&simplex| delaunay.infinite(simplex).is_none())
            .count(),
        points.len() - 2
    );
}

#[test]
fn points_that_are_all_cospherical_are_triangulated() {
    let points: Vec<[i64; 3]> = (-3..=3)
        .flat_map(|x| (-3..=3).flat_map(move |y| (-3..=3).map(move |z| [x, y, z])))
        .filter(|[x, y, z]| x * x + y * y + z * z == 9)
        .collect();
    assert_eq!(points.len(), 30);
    triangulated(&floats(&points), &mut Lcg(14));
}

#[test]
fn points_in_one_plane_but_one_are_triangulated_from_it() {
    let mut points: Vec<[i64; 3]> = (0..=4)
        .flat_map(|x| (0..=4).map(move |y| [x, y, 0]))
        .collect();
    points.push([1, 2, 3]);
    let delaunay = triangulated(&floats(&points), &mut Lcg(15));
    assert_eq!(volume(&delaunay, &points), 2 * 16 * 3);
}

#[test]
fn a_point_given_twice_is_an_error_naming_both() {
    let mut points: Vec<[f64; 3]> = floats(&lattice::<3>().0);
    points.push(points[37]);
    assert_eq!(
        Delaunay::new(coordinates(&points)).err(),
        Some(DelaunayError::Duplicate([37, 125]))
    );
    assert_eq!(
        Delaunay::new(coordinates(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-0.0, 0.0]
        ]))
        .err(),
        Some(DelaunayError::Duplicate([0, 3]))
    );
}
