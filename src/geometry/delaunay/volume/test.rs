use super::super::{
    Delaunay, SurfaceCriteria, VolumeCriteria,
    carve::test::{even_torus, fibonacci, volume},
    found::Found,
    surface::test::{angle, cube, fingerprint, torus},
    test::{check, coordinates},
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{Coordinate, csg::Sphere, oracle::SolidOracle, predicates::test::Lcg},
    math::{Tensor, TensorVec},
    units::{Angle, Length},
};
use alloc::collections::BTreeSet;
use core::{array::from_fn, f64::consts::PI};

pub(in super::super) fn criteria(
    size: f64,
    distance: f64,
    ratio: f64,
    cell: f64,
    points: usize,
) -> VolumeCriteria {
    VolumeCriteria::new(
        SurfaceCriteria::new(
            Angle::degrees(25.0),
            Length::meters(size),
            Length::meters(distance),
            points,
        ),
        ratio,
        Length::meters(cell),
    )
}

pub(in super::super) fn ball() -> Result<Sphere, AssertionError> {
    Ok(Sphere::new([0.0; 3].into(), Length::meters(1.0))?)
}

fn seed() -> Result<Delaunay<3>, AssertionError> {
    let mut points = fibonacci(30);
    points.extend(cube());
    Ok(Delaunay::try_from(coordinates(&points))?)
}

fn assert_meets(delaunay: &Delaunay<3>, solid: &impl SolidOracle, wanted: &VolumeCriteria) {
    delaunay.surface_facets(solid).iter().for_each(|facet| {
        assert!(facet.radius <= wanted.surface.size);
        assert!(facet.offset <= wanted.surface.limit(Default::default()) * (1.0 + 1e-6));
        assert!(angle(delaunay, facet) >= wanted.surface.angle.in_degrees() - 1e-9);
    });
    let inside: Vec<usize> = (0..delaunay.number_of_elements())
        .filter(|&element| {
            solid
                .signed_distance(&delaunay.circumcenter(element))
                .value()
                < 0.0
        })
        .collect();
    assert!(inside.len() > 100);
    inside.iter().for_each(|&element| {
        let radius = (&delaunay.circumcenter(element)
            - &delaunay.points[delaunay.element(element)[0]])
            .norm();
        assert!(radius <= wanted.size);
        assert!(delaunay.radius_edge_ratio(element) <= wanted.ratio * (1.0 + 1e-9));
    });
}

#[test]
fn a_ball_is_meshed_to_its_volume_with_every_criterion_met() -> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, 2.0, 0.35, 50_000);
    let mut delaunay = seed()?;
    let report = delaunay.refine_volume(&ball()?, &wanted);
    check(&delaunay)?;
    assert_eq!((report.bad_facets, report.bad_cells), (0, 0), "{report:?}");
    assert_meets(&delaunay, &ball()?, &wanted);
    let found = volume(&delaunay.carve(&ball()?));
    assert!(
        ((found - 4.0 * PI / 3.0) / (4.0 * PI / 3.0)).abs() < 0.03,
        "{found}"
    );
    Ok(())
}

#[test]
fn a_torus_is_meshed_to_its_volume_with_every_criterion_met() -> Result<(), AssertionError> {
    let torus = torus()?;
    let mut points = even_torus(1.0, 0.35, 0.35);
    points.extend(cube());
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let wanted = criteria(0.15, 0.01, 2.0, 0.2, 100_000);
    let report = delaunay.refine_volume(&torus, &wanted);
    check(&delaunay)?;
    assert_eq!((report.bad_facets, report.bad_cells), (0, 0), "{report:?}");
    assert_meets(&delaunay, &torus, &wanted);
    let found = volume(&delaunay.carve(&torus));
    let expected = 2.0 * PI.powi(2) * 0.35 * 0.35;
    assert!(((found - expected) / expected).abs() < 0.03, "{found}");
    Ok(())
}

fn on_surface(delaunay: &Delaunay<3>, solid: &impl SolidOracle) -> usize {
    (0..delaunay.points.len())
        .filter(|&node| solid.signed_distance(&delaunay.points[node]).value().abs() < 1e-8)
        .count()
}

#[test]
fn a_tetrahedron_whose_center_is_in_a_surface_ball_has_that_facet_refined_instead()
-> Result<(), AssertionError> {
    let wanted = criteria(0.5, 0.05, 1.5, 0.2, 50_000);
    let mut delaunay = seed()?;
    let report = delaunay.refine_volume(&ball()?, &wanted);
    check(&delaunay)?;
    assert!(report.encroached > 100, "{report:?}");
    assert_eq!((report.bad_facets, report.bad_cells), (0, 0));
    assert_meets(&delaunay, &ball()?, &wanted);
    let mut alone = seed()?;
    alone.refine_surface(&ball()?, &wanted.surface);
    assert!(on_surface(&delaunay, &ball()?) > on_surface(&alone, &ball()?) + 50);
    Ok(())
}

#[test]
fn without_a_limit_on_the_tetrahedra_it_is_the_refinement_of_the_surface()
-> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, f64::INFINITY, f64::INFINITY, 50_000);
    let (mut volume, mut surface) = (seed()?, seed()?);
    let report = volume.refine_volume(&ball()?, &wanted);
    surface.refine_surface(&ball()?, &wanted.surface);
    assert_eq!(report.encroached, 0);
    assert_eq!(volume.points.len(), surface.points.len());
    (0..volume.points.len()).for_each(|node| {
        assert_eq!(volume.points[node], surface.points[node]);
    });
    Ok(())
}

#[test]
fn the_limits_on_points_and_rounds_are_kept() -> Result<(), AssertionError> {
    let mut delaunay = seed()?;
    let report = delaunay.refine_volume(&ball()?, &criteria(0.3, 0.01, 2.0, 0.35, 25));
    assert_eq!(report.added, 25);
    assert!(report.bad_facets + report.bad_cells > 0);
    let mut delaunay = seed()?;
    let mut wanted = criteria(0.3, 0.01, 2.0, 0.35, 50_000);
    wanted.surface.rounds = 2;
    let report = delaunay.refine_volume(&ball()?, &wanted);
    assert_eq!(report.rounds, 2);
    assert!(report.bad_facets + report.bad_cells > 0);
    Ok(())
}

#[test]
fn the_tetrahedron_with_the_largest_circumradius_is_refined_first() -> Result<(), AssertionError> {
    let ball = ball()?;
    let mut delaunay = seed()?;
    let largest = (0..delaunay.number_of_elements())
        .filter(|&element| {
            ball.signed_distance(&delaunay.circumcenter(element))
                .value()
                < 0.0
        })
        .map(|element| {
            let center = delaunay.circumcenter(element);
            let radius = (&center - &delaunay.points[delaunay.element(element)[0]]).norm();
            (radius.value(), center)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or("there are no elements")?;
    let before = delaunay.points.len();
    let loose = VolumeCriteria::new(
        SurfaceCriteria::new(
            Angle::degrees(0.0),
            Length::meters(f64::INFINITY),
            Length::meters(f64::INFINITY),
            1,
        ),
        0.0,
        Length::meters(f64::INFINITY),
    );
    let report = delaunay.refine_volume(&ball, &loose);
    assert_eq!((report.added, report.encroached), (1, 0));
    assert_eq!(delaunay.points[before], largest.1);
    Ok(())
}

#[test]
fn the_facets_whose_balls_hold_a_point_are_found_from_the_cavity_of_the_point()
-> Result<(), AssertionError> {
    let ball = ball()?;
    let mut delaunay = seed()?;
    delaunay.refine_surface(
        &ball,
        &SurfaceCriteria::new(
            Angle::degrees(25.0),
            Length::meters(0.4),
            Length::meters(0.02),
            10_000,
        ),
    );
    let facets = delaunay.surface_facets(&ball);
    let mut random = Lcg(5);
    let mut found = 0;
    for _ in 0..400 {
        let point: Coordinate<3> = from_fn(|_| 1.2 * (2.0 * random.unit() - 1.0)).into();
        let wanted: BTreeSet<[usize; 3]> = facets
            .iter()
            .filter(|facet| (&point - &facet.center).norm() < facet.radius)
            .map(|facet| facet.nodes)
            .collect();
        let node = delaunay.points.len();
        delaunay.points.push(point.clone());
        let cavity = delaunay.cavity(node, 0)?;
        let held: BTreeSet<[usize; 3]> = delaunay
            .encroached(&cavity, &point, &ball, &mut Found::default())
            .iter()
            .map(|facet| facet.nodes)
            .collect();
        delaunay.points.swap_remove(node);
        assert_eq!(held, wanted);
        found += wanted.len();
    }
    assert!(found > 50, "{found}");
    Ok(())
}

fn came_to(
    delaunay: &Delaunay<3>,
    report: &super::VolumeReport,
) -> ((usize, usize, usize), (usize, usize, u64)) {
    (
        (report.added, report.rounds, report.encroached),
        fingerprint(delaunay),
    )
}

type CameTo = ((usize, usize, usize), (usize, usize, u64));

fn is_what_it_was(came: CameTo, optimized: CameTo, unoptimized: CameTo) {
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert_eq!(
            came,
            if cfg!(debug_assertions) {
                unoptimized
            } else {
                optimized
            }
        );
    } else {
        assert!(came.0.0 > 0);
    }
}

#[test]
fn refining_a_ball_adds_the_points_that_it_did_when_all_were_scanned_in_each_round()
-> Result<(), AssertionError> {
    let mut delaunay = seed()?;
    let report = delaunay.refine_volume(&ball()?, &criteria(0.3, 0.01, 2.0, 0.35, 50_000));
    is_what_it_was(
        came_to(&delaunay, &report),
        ((441, 13, 0), (479, 2355, 6249212998286568319)),
        ((446, 14, 0), (484, 2388, 2055175335060615958)),
    );
    Ok(())
}

#[test]
fn refining_a_ball_with_the_centers_in_surface_balls_adds_the_points_that_it_did_when_all_were_scanned_in_each_round()
-> Result<(), AssertionError> {
    let mut delaunay = seed()?;
    let report = delaunay.refine_volume(&ball()?, &criteria(0.5, 0.05, 1.5, 0.2, 50_000));
    is_what_it_was(
        came_to(&delaunay, &report),
        ((467, 12, 515), (505, 2898, 12537051772588850211)),
        ((468, 12, 513), (506, 2910, 16157991354131790575)),
    );
    Ok(())
}

#[test]
fn refining_a_torus_adds_the_points_that_it_did_when_all_were_scanned_in_each_round()
-> Result<(), AssertionError> {
    let mut points = even_torus(1.0, 0.35, 0.35);
    points.extend(cube());
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let report = delaunay.refine_volume(&torus()?, &criteria(0.15, 0.01, 2.0, 0.2, 100_000));
    is_what_it_was(
        came_to(&delaunay, &report),
        ((863, 15, 0), (979, 6352, 3723580133926930830)),
        ((863, 15, 0), (979, 6350, 6095818982967336531)),
    );
    Ok(())
}
