use super::{Predicates, Refinement, RefinementReport};
use crate::geometry::{
    Coordinates,
    delaunay::{
        Delaunay, DelaunayError,
        quality::radius_edge_ratio,
        test::{check, coordinates},
    },
    predicates::test::Lcg,
};
use crate::math::{Tensor, TensorVec};
use core::array::from_fn;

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

fn above<const D: usize>(delaunay: &Delaunay<D>, ratio: f64) -> usize
where
    Delaunay<D>: Predicates<D>,
{
    (0..delaunay.number_of_elements())
        .filter(|&element| {
            let found = delaunay.radius_edge_ratio(element);
            found > ratio || found.is_nan()
        })
        .count()
}

fn corners<const D: usize>(lengths: [f64; D]) -> Vec<[f64; D]> {
    (0..1 << D)
        .map(|corner| from_fn(|axis| lengths[axis] * ((corner >> axis) & 1) as f64))
        .collect()
}

fn refined<const D: usize>(
    points: Vec<[f64; D]>,
    ratio: f64,
) -> (Delaunay<D>, Vec<[f64; D]>, RefinementReport)
where
    Delaunay<D>: Predicates<D> + TryFrom<Coordinates<D>, Error = DelaunayError>,
{
    let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let report = delaunay.refine(&Refinement::new(ratio, 100_000));
    check(&delaunay);
    (delaunay, points, report)
}

macro_rules! refinement {
    ($name:ident, $dimension:literal, $ratio:expr, $lengths:expr, $scattered:literal, $fewer:expr) => {
        #[test]
        fn $name() {
            let mut random = Lcg(5);
            let lengths: [f64; $dimension] = $lengths;
            let mut points = corners(lengths);
            points.extend((0..$scattered).map(|_| -> [f64; $dimension] {
                from_fn(|axis| lengths[axis] * (0.05 + 0.9 * random.unit()))
            }));
            let before = {
                let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
                above(&delaunay, $ratio)
            };
            let (delaunay, _, report) = refined(points.clone(), $ratio);
            assert!(report.complete);
            assert!(before > 0 && report.added > 0);
            assert_eq!(delaunay.points().len(), points.len() + report.added);
            (points.len()..delaunay.points().len()).for_each(|node| {
                (0..$dimension).for_each(|axis| {
                    let x = delaunay.points()[node][axis].value();
                    assert!(0.0 < x && x < lengths[axis])
                })
            });
            assert_eq!(above(&delaunay, $ratio), report.skipped);
            assert!(!$fewer || report.skipped < before);
            let all: Vec<[f64; $dimension]> = (0..delaunay.points().len())
                .map(|node| from_fn(|axis| delaunay.points()[node][axis].value()))
                .collect();
            let rebuilt = Delaunay::try_from(coordinates(&all)).unwrap();
            assert_eq!(simplices(&delaunay), simplices(&rebuilt));
        }
    };
}

refinement!(
    a_slab_of_points_is_refined_in_the_plane,
    2,
    2f64.sqrt(),
    [10.0, 1.0],
    30,
    true
);
refinement!(
    a_slab_of_points_is_refined_in_space,
    3,
    2.0,
    [8.0, 1.0, 1.0],
    60,
    false
);

#[test]
fn a_tall_triangle_is_left_because_its_center_is_near_a_side_of_the_hull() {
    let mut delaunay =
        Delaunay::try_from(coordinates(&[[0.0, 0.0], [1.0, 0.0], [0.5, 10.0]])).unwrap();
    assert!(radius_edge_ratio(&delaunay.vertices(0)) > 2f64.sqrt());
    let report = delaunay.refine(&Refinement::new(2f64.sqrt(), 10));
    assert_eq!(
        report,
        RefinementReport {
            added: 0,
            rounds: 1,
            skipped: 1,
            complete: true
        }
    );
}

#[test]
fn a_flat_element_that_has_no_finite_center_is_left() {
    let mut delaunay = Delaunay::try_from(coordinates(&[
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [1.0, 1e-300],
    ]))
    .unwrap();
    let report = delaunay.refine(&Refinement::new(1.0, 10));
    assert_eq!(report.added, 0);
    assert!(report.complete)
}

#[test]
fn the_limits_on_points_and_rounds_are_kept() {
    let mut random = Lcg(9);
    let mut points = corners([10.0, 1.0, 1.0]);
    points.extend((0..40).map(|_| -> [f64; 3] {
        [
            10.0 * (0.05 + 0.9 * random.unit()),
            0.05 + 0.9 * random.unit(),
            0.05 + 0.9 * random.unit(),
        ]
    }));
    let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let report = delaunay.refine(&Refinement::new(1.0, 3));
    assert_eq!((report.added, report.complete), (3, false));
    assert_eq!(delaunay.points().len(), points.len() + 3);
    check(&delaunay);
    let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let mut settings = Refinement::new(1.0, 100_000);
    settings.rounds = 1;
    let report = delaunay.refine(&settings);
    assert_eq!((report.rounds, report.complete), (1, false));
    assert!(report.added > 0)
}

#[test]
fn nothing_is_added_where_nothing_is_above_the_ratio() {
    let mut delaunay = Delaunay::try_from(coordinates(&corners([1.0, 1.0, 1.0]))).unwrap();
    let report = delaunay.refine(&Refinement::new(2.0, 100));
    assert_eq!(
        report,
        RefinementReport {
            added: 0,
            rounds: 1,
            skipped: 0,
            complete: true
        }
    );
    assert_eq!(delaunay.points().len(), 8)
}

#[test]
fn a_simplex_is_held_by_the_cavity_of_a_point_only_where_the_point_is_near() {
    let points: Vec<[f64; 2]> = (0..25)
        .map(|node| [(node / 5) as f64, (node % 5) as f64])
        .collect();
    let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let node = delaunay.points().len();
    delaunay.points.push([0.3, 0.2].into());
    let cavity = delaunay.cavity(node, 0).unwrap();
    let sorted = |simplex: usize| {
        let mut nodes = delaunay.nodes(simplex).to_vec();
        nodes.sort_unstable();
        nodes
    };
    (0..delaunay.len()).for_each(|simplex| {
        let near = delaunay
            .nodes(simplex)
            .iter()
            .all(|&other| other == usize::MAX || points[other][0] + points[other][1] < 3.0);
        let far = delaunay
            .nodes(simplex)
            .iter()
            .any(|&other| other != usize::MAX && points[other][0] + points[other][1] > 4.0);
        if far {
            assert!(!delaunay.holds(&cavity, &sorted(simplex)))
        }
        if cavity.simplices.contains(&simplex) {
            assert!(near && delaunay.holds(&cavity, &sorted(simplex)))
        }
    });
    assert!(
        cavity
            .simplices
            .iter()
            .all(|&simplex| delaunay.infinite(simplex).is_none())
    )
}
