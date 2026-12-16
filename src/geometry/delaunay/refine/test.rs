use super::{INFINITE, Outcome, Predicates, Refinement, RefinementReport, encroached};
use crate::geometry::{
    Coordinate, Coordinates,
    delaunay::{
        Delaunay, DelaunayError,
        quality::{circumsphere, radius_edge_ratio},
        test::{check, coordinates},
    },
    predicates::test::Lcg,
};
use crate::math::assert::AssertionError;
use crate::{
    hash::FxHashSet,
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use core::{array::from_fn, f64::consts::PI};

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
) -> Result<(Delaunay<D>, Vec<[f64; D]>, RefinementReport), AssertionError>
where
    Delaunay<D>: Predicates<D> + TryFrom<Coordinates<D>, Error = DelaunayError>,
{
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let report = delaunay.refine(&Refinement::new(ratio, 100_000));
    check(&delaunay)?;
    Ok((delaunay, points, report))
}

macro_rules! refinement {
    ($name:ident, $dimension:literal, $ratio:expr, $lengths:expr, $scattered:literal, $fewer:expr) => {
        #[test]
        fn $name() -> Result<(), AssertionError> {
            let mut random = Lcg(5);
            let lengths: [f64; $dimension] = $lengths;
            let mut points = corners(lengths);
            points.extend((0..$scattered).map(|_| -> [f64; $dimension] {
                from_fn(|axis| lengths[axis] * (0.05 + 0.9 * random.unit()))
            }));
            let before = {
                let delaunay = Delaunay::try_from(coordinates(&points))?;
                above(&delaunay, $ratio)
            };
            let (delaunay, _, report) = refined(points.clone(), $ratio)?;
            assert!(report.complete);
            assert!(before > 0 && report.added > 0);
            assert_eq!(delaunay.points().len(), points.len() + report.added);
            (points.len()..delaunay.points().len()).for_each(|node| {
                (0..$dimension).for_each(|axis| {
                    let x = delaunay.points()[node][axis];
                    assert!(Length::meters(0.0) < x && x < Length::meters(lengths[axis]))
                })
            });
            assert_eq!(above(&delaunay, $ratio), report.skipped);
            assert!(!$fewer || report.skipped < before);
            let rebuilt = Delaunay::try_from(delaunay.points().clone())?;
            assert_eq!(simplices(&delaunay), simplices(&rebuilt));
            Ok(())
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
fn a_tall_triangle_is_left_because_its_center_is_near_a_side_of_the_hull()
-> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&[[0.0, 0.0], [1.0, 0.0], [0.5, 10.0]]))?;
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
    Ok(())
}

#[test]
fn a_flat_element_that_has_no_finite_center_is_left() -> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&[
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [1.0, 1e-300],
    ]))?;
    let report = delaunay.refine(&Refinement::new(1.0, 10));
    assert_eq!(report.added, 0);
    assert!(report.complete);
    Ok(())
}

#[test]
fn the_limits_on_points_and_rounds_are_kept() -> Result<(), AssertionError> {
    let mut random = Lcg(9);
    let mut points = corners([10.0, 1.0, 1.0]);
    points.extend((0..40).map(|_| -> [f64; 3] {
        [
            10.0 * (0.05 + 0.9 * random.unit()),
            0.05 + 0.9 * random.unit(),
            0.05 + 0.9 * random.unit(),
        ]
    }));
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let report = delaunay.refine(&Refinement::new(1.0, 3));
    assert_eq!((report.added, report.complete), (3, false));
    assert_eq!(delaunay.points().len(), points.len() + 3);
    check(&delaunay)?;
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let mut settings = Refinement::new(1.0, 100_000);
    settings.rounds = 1;
    let report = delaunay.refine(&settings);
    assert_eq!((report.rounds, report.complete), (1, false));
    assert!(report.added > 0);
    Ok(())
}

#[test]
fn nothing_is_added_where_nothing_is_above_the_ratio() -> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&corners([1.0, 1.0, 1.0])))?;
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
    assert_eq!(delaunay.points().len(), 8);
    Ok(())
}

#[test]
fn a_simplex_is_held_by_the_cavity_of_a_point_only_where_the_point_is_near()
-> Result<(), AssertionError> {
    let points: Vec<[f64; 2]> = (0..25)
        .map(|node| [(node / 5) as f64, (node % 5) as f64])
        .collect();
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let node = delaunay.points().len();
    delaunay.points.push([0.3, 0.2].into());
    let cavity = delaunay.cavity(node, 0)?;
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
    );
    Ok(())
}

#[test]
fn the_cavity_found_from_where_the_walk_ends_is_the_cavity_found_from_any_hint()
-> Result<(), AssertionError> {
    let points: Vec<[f64; 2]> = (0..25)
        .map(|node| [(node / 5) as f64, (node % 5) as f64])
        .collect();
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let node = delaunay.points().len();
    let point: Coordinate<2> = [3.3, 1.6].into();
    delaunay.points.push(point.clone());
    let last = delaunay.len() - 1;
    for hint in [0, delaunay.len() / 2, last] {
        let start = delaunay.walk(&point, hint);
        let from_hint = delaunay.cavity(node, hint)?;
        let from_start = delaunay.cavity_from(node, start)?;
        assert!(!from_hint.simplices.is_empty());
        assert_eq!(from_hint.simplices, from_start.simplices);
        assert!(from_start.simplices.contains(&start));
    }
    Ok(())
}

fn above_size<const D: usize>(delaunay: &Delaunay<D>, size: f64) -> usize
where
    Delaunay<D>: super::Predicates<D>,
{
    (0..delaunay.number_of_elements())
        .filter(|&element| {
            circumsphere(&delaunay.vertices(element)).1 > Length::meters(size * (1.0 + 1e-9))
        })
        .count()
}

#[test]
fn a_size_that_is_no_limit_changes_nothing() -> Result<(), AssertionError> {
    let mut random = Lcg(3);
    let mut points = corners([8.0, 1.0, 1.0]);
    points.extend((0..60).map(|_| -> [f64; 3] {
        from_fn(|axis| [8.0, 1.0, 1.0][axis] * (0.05 + 0.9 * random.unit()))
    }));
    let mut plain = Delaunay::try_from(coordinates(&points))?;
    let expected = plain.refine(&Refinement::new(2.0, 100_000));
    for size in [f64::INFINITY, f64::NAN].into_iter() {
        let mut delaunay = Delaunay::try_from(coordinates(&points))?;
        let report =
            delaunay.refine_with_size(&Refinement::new(2.0, 100_000), |_| Length::meters(size));
        assert_eq!(report, expected);
        assert_eq!(simplices(&delaunay), simplices(&plain));
    }
    Ok(())
}

fn square(spacing: f64) -> Vec<[f64; 2]> {
    let count = (1.0 / spacing).round() as usize;
    (0..4 * count)
        .map(|step| {
            let (side, at) = (step / count, (step % count) as f64 / count as f64);
            [[at, 0.0], [1.0, at], [1.0 - at, 1.0], [0.0, 1.0 - at]][side]
        })
        .collect()
}

#[test]
fn a_constant_size_bounds_the_circumradius_of_the_elements_that_are_not_left()
-> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&square(0.1)))?;
    let report = delaunay.refine_with_size(&Refinement::new(f64::INFINITY, 100_000), |_| {
        Length::meters(0.1)
    });
    check(&delaunay)?;
    assert!(report.complete && report.added > 20);
    assert_eq!(above_size(&delaunay, 0.1), report.skipped);
    assert!(report.skipped < delaunay.number_of_elements() / 4);
    Ok(())
}

#[test]
fn a_size_that_grows_puts_more_points_where_it_is_small() -> Result<(), AssertionError> {
    let boundary = square(0.05);
    let mut delaunay = Delaunay::try_from(coordinates(&boundary))?;
    let report = delaunay.refine_with_size(&Refinement::new(f64::INFINITY, 100_000), |point| {
        Length::meters(0.05) + point[0] * 0.3
    });
    assert!(report.complete);
    let added = || (boundary.len()..delaunay.points().len()).map(|node| delaunay.points()[node][0]);
    let (fine, coarse) = (
        added().filter(|&x| x < Length::meters(0.5)).count(),
        added().filter(|&x| x >= Length::meters(0.5)).count(),
    );
    assert!(
        fine > 3 * coarse && coarse > 0,
        "{fine} points where it is small, {coarse} elsewhere"
    );
    let rebuilt = Delaunay::try_from(delaunay.points().clone())?;
    assert_eq!(simplices(&delaunay), simplices(&rebuilt));
    Ok(())
}

#[test]
fn a_size_that_cannot_be_met_is_ended_by_the_limit_on_points() -> Result<(), AssertionError> {
    let mut random = Lcg(4);
    let mut points = square(0.25);
    points.extend((0..30).map(|_| -> [f64; 2] { from_fn(|_| 0.1 + 0.8 * random.unit()) }));
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let report =
        delaunay.refine_with_size(&Refinement::new(f64::INFINITY, 10), |_| Length::meters(0.0));
    assert_eq!((report.added, report.complete), (10, false));
    check(&delaunay)?;
    Ok(())
}

#[test]
fn a_negative_size_cannot_be_met_either() -> Result<(), AssertionError> {
    for wanted in [-1.0, -0.0] {
        let mut delaunay = Delaunay::try_from(coordinates(&square(0.25)))?;
        let report = delaunay.refine_with_size(&Refinement::new(f64::INFINITY, 10), |_| {
            Length::meters(wanted)
        });
        assert_eq!((report.added, report.complete), (10, false));
        check(&delaunay)?;
    }
    Ok(())
}

#[test]
fn the_size_is_asked_for_at_the_center_of_the_circle_of_an_element() -> Result<(), AssertionError> {
    let mut random = Lcg(6);
    let mut points = square(0.25);
    points.extend((0..30).map(|_| -> [f64; 2] { from_fn(|_| 0.1 + 0.8 * random.unit()) }));
    let fresh = || Delaunay::try_from(coordinates(&points));
    let mut refined = 0;
    for element in 0..fresh()?.number_of_elements() {
        let mut delaunay = fresh()?;
        let wanted = delaunay.circumcenter(element);
        let report = delaunay.refine_with_size(&Refinement::new(f64::INFINITY, 1), |point| {
            let near = (point - &wanted).norm() < Length::meters(1e-12);
            Length::meters(if near { 0.0 } else { f64::INFINITY })
        });
        if report.added == 1 {
            refined += 1;
            let node = delaunay.points().len() - 1;
            assert!((&delaunay.points()[node] - &wanted).norm() < Length::meters(1e-12))
        }
    }

    assert!(refined > 10);
    Ok(())
}

#[test]
fn points_on_a_sphere_are_refined_as_they_were_before_destroyed_simplices_were_skipped()
-> Result<(), AssertionError> {
    let golden = PI * (3.0 - 5f64.sqrt());
    let points: Vec<[f64; 3]> = (0..600)
        .map(|node| {
            let z = 1.0 - 2.0 * (node as f64 + 0.5) / 600.0;
            let radius = (1.0 - z * z).sqrt();
            let angle = golden * node as f64;
            [radius * angle.cos(), radius * angle.sin(), z]
        })
        .collect();
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let report = delaunay.refine(&Refinement::new(2.0, 100_000));
    assert_eq!(
        report,
        RefinementReport {
            added: 65,
            rounds: 5,
            skipped: 0,
            complete: true
        }
    );
    assert_eq!(delaunay.number_of_elements(), 1912);
    check(&delaunay)?;
    assert_eq!(above(&delaunay, 2.0), 0);
    Ok(())
}

#[test]
fn a_distance_that_is_not_a_number_is_taken_as_too_near() {
    assert!(encroached(1.0, 2.0));
    assert!(!encroached(2.0, 1.0));
    assert!(!encroached(1.0, 1.0));
    assert!(encroached(f64::NAN, 1.0));
    assert!(encroached(1.0, f64::NAN));
}

#[test]
fn an_element_whose_center_is_not_in_its_own_sphere_is_skipped_and_nothing_is_added()
-> Result<(), AssertionError> {
    let mut random = Lcg(3);
    let points: Vec<[f64; 2]> = (0..64)
        .map(|node| {
            [
                (node % 8) as f64 + 0.3 * random.unit(),
                (node / 8) as f64 + 0.3 * random.unit(),
            ]
        })
        .collect();
    let delaunay = || Delaunay::try_from(coordinates(&points));
    let middle = delaunay()?;
    let nodes = |delaunay: &Delaunay<2>, element: usize| {
        let mut nodes = delaunay.nodes(element).to_vec();
        nodes.sort_unstable();
        nodes
    };
    let distance = |element: usize| {
        let center = circumsphere(&middle.vertices(element)).0;
        (0..2)
            .map(|axis| (center[axis].value() - 3.5).powi(2))
            .sum::<f64>()
    };
    let (inner, outer) = (
        (0..middle.elements)
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .ok_or("there are no elements")?,
        (0..middle.elements)
            .max_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .ok_or("there are no elements")?,
    );
    let key = |delaunay: &Delaunay<2>, element: usize| {
        let mut key = [INFINITE; 4];
        key[..3].copy_from_slice(&nodes(delaunay, element));
        key
    };
    let center = circumsphere(&middle.vertices(inner)).0;
    let attempt = |element: usize| -> Result<_, AssertionError> {
        let mut delaunay = delaunay()?;
        let wanted = key(&delaunay, element);
        let outcome = delaunay.refine_one(
            &wanted,
            center.clone(),
            0,
            &mut FxHashSet::default(),
            &|delaunay, simplex| delaunay.infinite(simplex).is_none(),
        );
        Ok((outcome, delaunay.points().len()))
    };
    let (control, points_after) = attempt(inner)?;
    assert!(matches!(control, Outcome::Added(_)));
    assert_eq!(points_after, points.len() + 1);
    let (outcome, points_after) = attempt(outer)?;
    assert!(matches!(outcome, Outcome::Skipped));
    assert_eq!(points_after, points.len());
    Ok(())
}

fn area(delaunay: &Delaunay<2>, simplex: usize) -> f64 {
    let [a, b, c] = from_fn(|slot| &delaunay.points[delaunay.nodes(simplex)[slot]]);
    let (e, f) = (b - a, c - a);
    0.5 * (e[0] * f[1] - e[1] * f[0]).value().abs()
}

fn refined_inside_random_simplices(seed: u64) -> Result<usize, AssertionError> {
    let ratio = 2f64.sqrt();
    let mut random = Lcg(seed);
    let mut points = square(0.05);
    points.extend((0..80).map(|_| -> [f64; 2] { from_fn(|_| 0.02 + 0.96 * random.unit()) }));
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let (mut left, mut right) = (FxHashSet::default(), FxHashSet::default());
    (0..delaunay.elements).for_each(|element| {
        let key = super::key(delaunay.nodes(element));
        if random.unit() < 0.7 {
            left.insert(key);
        } else {
            right.insert(key);
        }
    });
    let before = points.len();
    let inside = |delaunay: &Delaunay<2>, simplex: usize| {
        delaunay.infinite(simplex).is_none()
            && (delaunay.nodes(simplex).iter().any(|&node| node >= before)
                || left.contains(&super::key(delaunay.nodes(simplex))))
    };
    let total = |delaunay: &Delaunay<2>| -> f64 {
        (0..delaunay.elements)
            .filter(|&element| inside(delaunay, element))
            .map(|element| area(delaunay, element))
            .sum()
    };
    let area_before = total(&delaunay);
    let report = delaunay.refine_where(
        &Refinement::new(ratio, 100_000),
        |_| Quantity::new(f64::INFINITY),
        inside,
    );
    check(&delaunay)?;
    assert!(report.complete, "{report:?}");
    assert!((total(&delaunay) - area_before).abs() < 1e-12 * area_before);
    let kept = (0..delaunay.elements)
        .filter(|&element| right.contains(&super::key(delaunay.nodes(element))))
        .count();
    assert_eq!(kept, right.len());
    let above = |element: usize| {
        let found = delaunay.radius_edge_ratio(element);
        found > ratio || found.is_nan()
    };
    let inside_above = (0..delaunay.elements)
        .filter(|&element| inside(&delaunay, element) && above(element))
        .count();
    assert_eq!(inside_above, report.skipped);
    assert!((0..delaunay.elements).any(|element| !inside(&delaunay, element) && above(element)));
    Ok(report.added)
}

#[test]
fn only_the_simplices_that_are_inside_are_refined_and_the_faces_around_them_stay()
-> Result<(), AssertionError> {
    let added = (1..=40)
        .map(refined_inside_random_simplices)
        .sum::<Result<usize, AssertionError>>()?;
    assert!(added > 100, "{added}");
    Ok(())
}

#[test]
fn a_center_near_a_face_between_inside_and_outside_is_left_though_its_cavity_is_all_inside()
-> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&[
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, 10.0],
        [0.5, -10.0],
        [-100.0, 5.0],
        [101.0, 5.0],
    ]))?;
    let tall = (0..delaunay.elements)
        .find(|&element| {
            let mut nodes = delaunay.nodes(element).to_vec();
            nodes.sort_unstable();
            nodes == [0, 1, 2]
        })
        .ok_or("there is no tall triangle")?;
    assert!(
        delaunay
            .neighbors(tall)
            .iter()
            .all(|&neighbor| delaunay.infinite(neighbor).is_none())
    );
    let wanted = super::key(&[0, 1, 2]);
    let report = delaunay.refine_where(
        &Refinement::new(2f64.sqrt(), 10),
        |_| Quantity::new(f64::INFINITY),
        |delaunay, simplex| super::key(delaunay.nodes(simplex)) == wanted,
    );
    assert_eq!(
        report,
        RefinementReport {
            added: 0,
            rounds: 1,
            skipped: 1,
            complete: true
        }
    );
    Ok(())
}
