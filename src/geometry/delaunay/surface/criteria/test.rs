use super::{SurfaceCriteria, SurfaceReport};
use crate::geometry::mesh::differential::sizing::Tolerance;
use crate::math::{Quantity, assert::AssertionError};
use crate::{
    geometry::{
        delaunay::{
            Delaunay,
            carve::test::even_torus,
            surface::test::{angle, criteria, cube, offset, torus},
            test::coordinates,
        },
        predicates::test::Lcg,
    },
    units::{Angle, Length},
};
use core::array::from_fn;

#[test]
fn criteria_for_the_angle_the_size_and_the_distance_give_at_most_the_points_in_64_rounds() {
    let SurfaceCriteria {
        angle,
        size,
        distance,
        points,
        rounds,
    } = SurfaceCriteria::new(
        Angle::degrees(25.0),
        Length::meters(0.5),
        Length::meters(0.01),
        7,
    );
    assert_eq!((angle, points, rounds), (Angle::degrees(25.0), 7, 64));
    assert_eq!(
        (size, distance),
        (Length::meters(0.5), Length::meters(0.01).into())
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
fn a_facet_is_bad_if_its_ball_is_too_large_or_it_is_too_far_from_the_surface_or_too_flat()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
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
    Ok(())
}

#[test]
fn the_smallest_angle_of_a_triangle_is_that_found_from_its_sides_in_degrees()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    delaunay.surface_facets(&torus).iter().for_each(|facet| {
        assert!(
            (delaunay.smallest_angle(&facet.nodes).in_degrees() - angle(&delaunay, facet)).abs()
                < 1e-9
        )
    });
    Ok(())
}

#[test]
fn the_smallest_angle_of_nodes_on_a_line_is_a_number_near_nothing() -> Result<(), AssertionError> {
    let mut random = Lcg(3);
    for _ in 0..200 {
        let origin: [f64; 3] = from_fn(|_| random.unit() - 0.5);
        let direction: [f64; 3] = from_fn(|_| random.unit() - 0.5);
        let mut points: Vec<[f64; 3]> = cube().collect();
        points.extend([0.1, 0.45, 0.8].map(|t| from_fn(|axis| origin[axis] + t * direction[axis])));
        let delaunay = Delaunay::try_from(coordinates(&points))?;
        let smallest = delaunay.smallest_angle(&[8, 9, 10]).in_degrees();
        assert!(smallest.is_finite() && smallest < 1e-3);
    }
    Ok(())
}

#[test]
fn the_largest_offset_is_the_length_or_the_fraction_of_the_radius_of_curvature_where_it_is_known() {
    let length = Length::meters(0.01);
    let absolute = SurfaceCriteria::new(Angle::degrees(0.0), length, length, 0);
    assert!(!absolute.is_relative());
    [0.0, 2.0, 50.0]
        .into_iter()
        .for_each(|curvature| assert_eq!(absolute.limit(Quantity::new(curvature)), length));
    let relative = SurfaceCriteria::new(Angle::degrees(0.0), length, Tolerance::Relative(0.1), 0);
    assert!(relative.is_relative());
    assert_eq!(relative.limit(Quantity::new(4.0)), Quantity::new(0.025));
    assert_eq!(
        relative.limit(Quantity::new(0.0)),
        Quantity::new(f64::INFINITY)
    );
}
