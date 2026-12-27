use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        csg::Sphere,
        delaunay::{
            Delaunay, SurfaceCriteria,
            carve::test::{even_torus, volume},
            found::Found,
            surface::test::{
                angle, criteria, fingerprint, offset, position, random_ball, seed_ball, torus,
            },
            test::{check, coordinates},
        },
        mesh::differential::sizing::Tolerance,
        oracle::SolidOracle,
    },
    math::Tensor,
    units::{Angle, Length},
};
use core::{array::from_fn, f64::consts::PI};

#[test]
fn a_limit_on_the_size_of_the_balls_is_met_by_points_on_the_surface() -> Result<(), AssertionError>
{
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let points = seed_ball();
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .any(|facet| facet.radius.value() > 0.3)
    );
    let report = delaunay.refine_surface(&ball, &criteria(0.0, 0.3, f64::INFINITY, 10_000));
    check(&delaunay)?;
    assert_eq!(report.bad, 0);
    assert!(report.added > 20);
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .all(|facet| facet.radius.value() <= 0.3)
    );
    (points.len()..delaunay.points.len()).for_each(|node| {
        let point = delaunay.points[node].clone();
        assert!(ball.signed_distance(&point).value().abs() < 1e-8)
    });
    Ok(())
}

#[test]
fn a_limit_on_the_angles_of_the_facets_is_met() -> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut delaunay = Delaunay::try_from(coordinates(&random_ball()))?;
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .any(|facet| angle(&delaunay, facet) < 25.0)
    );
    let report =
        delaunay.refine_surface(&ball, &criteria(25.0, f64::INFINITY, f64::INFINITY, 10_000));
    check(&delaunay)?;
    assert_eq!(report.bad, 0);
    assert!(report.added > 0);
    delaunay
        .surface_facets(&ball)
        .iter()
        .for_each(|facet| assert!(angle(&delaunay, facet) >= 25.0 - 1e-9));
    Ok(())
}

#[test]
fn a_limit_on_how_far_the_surface_is_from_the_facets_is_met() -> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut delaunay = Delaunay::try_from(coordinates(&seed_ball()))?;
    let report = delaunay.refine_surface(&ball, &criteria(0.0, f64::INFINITY, 0.02, 10_000));
    check(&delaunay)?;
    assert_eq!(report.bad, 0);
    assert!(report.added > 20);
    delaunay
        .surface_facets(&ball)
        .iter()
        .for_each(|facet| assert!(offset(&delaunay, facet) <= 0.02 * (1.0 + 1e-6)));
    Ok(())
}

#[test]
fn a_torus_is_meshed_to_its_volume_from_a_coarse_sample() -> Result<(), AssertionError> {
    let torus = torus()?;
    let mut points = even_torus(1.0, 0.35, 0.35);
    points.extend(
        (0..8).map(|corner| from_fn(|axis| if corner >> axis & 1 == 1 { 3.0 } else { -3.0 })),
    );
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let report = delaunay.refine_surface(&torus, &criteria(25.0, 0.15, 0.01, 20_000));
    check(&delaunay)?;
    assert_eq!(report.bad, 0, "{report:?}");
    let found = volume(&delaunay.carve(&torus));
    let wanted = 2.0 * PI.powi(2) * 1.0 * 0.35 * 0.35;
    assert!(
        ((found - wanted) / wanted).abs() < 0.02,
        "{found} against {wanted} {report:?}"
    );
    Ok(())
}

#[test]
fn the_limits_on_points_and_rounds_are_kept() -> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut delaunay = Delaunay::try_from(coordinates(&seed_ball()))?;
    let report = delaunay.refine_surface(&ball, &criteria(25.0, 0.1, 0.01, 10));
    assert_eq!((report.added, report.bad > 0), (10, true));
    let mut delaunay = Delaunay::try_from(coordinates(&seed_ball()))?;
    let mut settings = criteria(25.0, 0.1, 0.01, 10_000);
    settings.rounds = 1;
    let report = delaunay.refine_surface(&ball, &settings);
    assert_eq!((report.rounds, report.bad > 0), (1, true));
    Ok(())
}

#[test]
fn the_facet_with_the_largest_ball_is_refined_first() -> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut delaunay = Delaunay::try_from(coordinates(&random_ball()))?;
    let largest = delaunay
        .surface_facets(&ball)
        .into_iter()
        .max_by(|a, b| a.radius.value().total_cmp(&b.radius.value()))
        .ok_or("there are no surface facets")?;
    let before = delaunay.points.len();
    delaunay.refine_surface(&ball, &criteria(0.0, 0.0, f64::INFINITY, 1));
    assert_eq!(delaunay.points.len(), before + 1);
    assert_eq!(
        position(&delaunay, before),
        from_fn(|axis| largest.center[axis].value())
    );
    Ok(())
}

#[test]
fn refining_the_surface_adds_the_points_that_it_did_when_all_were_scanned_in_each_round()
-> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut delaunay = Delaunay::try_from(coordinates(&random_ball()))?;
    let report = delaunay.refine_surface(&ball, &criteria(25.0, 0.3, 0.02, 10_000));
    let came = ((report.added, report.rounds), fingerprint(&delaunay));
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert_eq!(
            came,
            if cfg!(debug_assertions) {
                ((201, 9), (233, 1168, 3469774215187324473))
            } else {
                ((200, 9), (232, 1171, 13673164063647068367))
            }
        );
    } else {
        assert!(came.0.0 > 0);
    }
    Ok(())
}

#[test]
fn a_fraction_of_the_radius_of_curvature_is_met_as_the_length_it_is_where_the_ball_is_all_one_radius()
-> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let ask = |distance: Tolerance| -> Result<_, AssertionError> {
        let mut delaunay = Delaunay::try_from(coordinates(&random_ball()))?;
        let criteria =
            SurfaceCriteria::new(Angle::degrees(25.0), Length::meters(0.3), distance, 10_000);
        let report = delaunay.refine_surface(&ball, &criteria);
        Ok((report, fingerprint(&delaunay), delaunay))
    };
    let (absolute, fingerprint_absolute, delaunay) = ask(Length::meters(0.02).into())?;
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .all(|facet| facet.curvature.value() == 0.0)
    );
    let (relative, fingerprint_relative, delaunay) = ask(Tolerance::Relative(0.02))?;
    assert_eq!(
        (absolute, fingerprint_absolute),
        (relative, fingerprint_relative)
    );
    let mut found = Found {
        curvature: true,
        ..Found::default()
    };
    let facets = delaunay.facets(&ball, &mut found);
    assert!(!facets.is_empty());
    facets
        .iter()
        .for_each(|facet| assert_eq!(facet.curvature.value(), 1.0));
    Ok(())
}

#[test]
fn a_fraction_of_the_radius_of_curvature_gives_a_smaller_limit_where_the_surface_curves_more()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let mut delaunay = Delaunay::try_from(coordinates(&even_torus(1.0, 0.35, 0.1)))?;
    let criteria = SurfaceCriteria::new(
        Angle::degrees(0.0),
        Length::meters(f64::INFINITY),
        Tolerance::Relative(0.02),
        20_000,
    );
    let report = delaunay.refine_surface(&torus, &criteria);
    assert_eq!(report.bad, 0);
    let mut found = Found {
        curvature: true,
        ..Found::default()
    };
    delaunay
        .facets(&torus, &mut found)
        .iter()
        .for_each(|facet| {
            assert!(facet.curvature.value() > 0.0);
            assert!(facet.offset.value() * facet.curvature.value() <= 0.02 * (1.0 + 1e-9));
        });
    Ok(())
}
