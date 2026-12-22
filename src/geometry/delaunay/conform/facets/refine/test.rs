use super::{
    super::super::{
        super::Delaunay,
        Boundary, Constraints,
        test::{delaunay, tetrahedron, turned},
    },
    FacetReport, Refiner,
};
use crate::math::assert::AssertionError;
use crate::units::Angle;
use crate::{
    geometry::mesh::{
        Watertight,
        test::{cuboid, watertight},
    },
    math::CrossProduct,
};

fn volume(delaunay: &Delaunay<3>, inside: &[bool]) -> f64 {
    let points = delaunay.points();
    (0..delaunay.number_of_elements())
        .filter(|&element| inside[element])
        .map(|element| {
            let [a, b, c, d] = delaunay.element(element).map(|node| &points[node]);
            ((b - a).cross(c - a) * (d - a)).value().abs()
        })
        .sum()
}

fn enclosed_volume(solid: &Watertight) -> f64 {
    let points = solid.mesh().coordinates();
    solid
        .faces()
        .iter()
        .map(|&[a, b, c]| (points[a].cross(&points[b]) * &points[c]).value())
        .sum::<f64>()
        .abs()
}

fn refined(
    solid: &Watertight,
    points: usize,
) -> Result<(Delaunay<3>, FacetReport), AssertionError> {
    let mut delaunay = delaunay(solid)?;
    let conform = delaunay.conform(solid, Boundary::Exact, 10_000)?;
    assert!(conform.unrecovered.is_empty());
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let report = delaunay.refine_facets(&constraints, points);
    let refiner = Refiner::new(&delaunay, &constraints, 0);
    assert!(refiner.segments.bad().is_empty());
    assert_eq!(refiner.bad(&delaunay).len(), report.left);
    let protected = delaunay.recover(&constraints)?;
    let inside = delaunay.enclosed(&protected);
    let whole = enclosed_volume(solid);
    assert!((volume(&delaunay, &inside) - whole).abs() < 1e-9 * whole);
    Ok((delaunay, report))
}

#[test]
fn long_facets_are_refined_until_none_of_their_triangles_is_thin() -> Result<(), AssertionError> {
    for solid in [
        watertight(cuboid([0.0; 3], [8.0, 1.0, 1.0])),
        watertight(cuboid([0.0; 3], [5.0, 4.0, 0.5])),
        watertight(cuboid([0.0; 3], [20.0, 1.0, 3.0])),
    ] {
        let (_, report) = refined(&solid, 10_000)?;
        assert_eq!(report.left, 0, "{report:?}");
        assert!(report.points + report.splits > 0);
    }
    Ok(())
}

#[test]
fn no_more_points_are_added_than_the_limit() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [8.0, 1.0, 1.0]));
    let (_, report) = refined(&solid, 3)?;
    assert!(report.points <= 3, "{report:?}");
    assert!(report.left > 0);
    Ok(())
}

#[test]
fn facets_without_thin_triangles_are_left_as_they_are() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [1.0, 1.0, 1.0]));
    let (_, report) = refined(&solid, 10_000)?;
    assert_eq!(report, FacetReport::default());
    Ok(())
}

#[test]
fn facets_at_sharp_angles_are_refined_up_to_the_limit_and_recovered() -> Result<(), AssertionError>
{
    let solid = turned(
        &watertight(cuboid([0.0; 3], [8.0, 1.0, 1.0])),
        Angle::radians(0.37),
    );
    let (_, report) = refined(&solid, 500)?;
    assert!(report.points > 0 && report.left > 0, "{report:?}");
    Ok(())
}

#[test]
fn a_center_that_rounding_cannot_tell_from_a_segment_is_not_placed() -> Result<(), AssertionError> {
    let solid = tetrahedron();
    let delaunay = delaunay(&solid)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let refiner = Refiner::new(&delaunay, &constraints, 0);
    let facet = constraints
        .facets
        .iter()
        .position(|facet| facet.triangles[0].iter().all(|&node| node < 3))
        .ok_or("no facet of the first three nodes")?;
    let (near, far) = (0.999_999_999_999_995_2, 4.782_723_188_121_539e-15);
    let past = 1.000_000_000_000_004;
    for point in [
        [near, far, 0.0],
        [far, near, 0.0],
        [past, far, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [2.0, 2.0, 0.0],
    ] {
        assert!(
            refiner.locate(&delaunay, facet, &point.into()).is_none(),
            "{point:?}"
        );
    }
    assert!(
        refiner
            .locate(&delaunay, facet, &[0.25, 0.25, 0.0].into())
            .is_some()
    );
    Ok(())
}
