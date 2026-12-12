use super::{SurfaceCriteria, SurfaceReport};
use crate::{
    geometry::delaunay::{
        Delaunay,
        carve::test::even_torus,
        surface::test::{angle, criteria, offset, torus},
        test::coordinates,
    },
    units::Length,
};

#[test]
fn criteria_for_the_angle_the_size_and_the_distance_give_at_most_the_points_in_64_rounds() {
    let SurfaceCriteria {
        angle,
        size,
        distance,
        points,
        rounds,
    } = SurfaceCriteria::new(25.0, Length::meters(0.5), Length::meters(0.01), 7);
    assert_eq!((angle, points, rounds), (25.0, 7, 64));
    assert_eq!(
        (size, distance),
        (Length::meters(0.5), Length::meters(0.01))
    );
}

#[test]
fn a_report_is_what_was_added_in_how_many_rounds_with_how_many_left() {
    let report = SurfaceReport {
        added: 3,
        rounds: 2,
        bad: 1,
    };
    assert_eq!(
        format!("{report:?}"),
        "SurfaceReport { added: 3, rounds: 2, bad: 1 }"
    );
}

#[test]
fn a_facet_is_bad_if_its_ball_is_too_large_or_it_is_too_far_from_the_surface_or_too_flat() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let facets = delaunay.surface_facets(&torus);
    let none = f64::INFINITY;
    facets.iter().for_each(|facet| {
        let (radius, offset, angle) = (
            facet.radius.value(),
            offset(&delaunay, facet),
            angle(&delaunay, facet),
        );
        assert!(!delaunay.is_bad(facet, &criteria(0.0, none, none, 0)));
        assert!(delaunay.is_bad(facet, &criteria(0.0, radius * 0.99, none, 0)));
        assert!(!delaunay.is_bad(facet, &criteria(0.0, radius * 1.01, none, 0)));
        assert!(delaunay.is_bad(facet, &criteria(0.0, none, facet.offset.value() * 0.99, 0)));
        assert!(!delaunay.is_bad(
            facet,
            &criteria(0.0, none, facet.offset.value() * 1.01 + 1e-12, 0)
        ));
        assert!(delaunay.is_bad(facet, &criteria(angle + 0.01, none, none, 0)));
        assert!(!delaunay.is_bad(facet, &criteria(angle - 0.01, none, none, 0)));
        assert!((offset - facet.offset.value()).abs() < 1e-6 * radius);
    });
}

#[test]
fn the_smallest_angle_of_a_triangle_is_in_degrees() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    delaunay.surface_facets(&torus).iter().for_each(|facet| {
        assert!((delaunay.smallest_angle(&facet.nodes) - angle(&delaunay, facet)).abs() < 1e-9)
    });
}
