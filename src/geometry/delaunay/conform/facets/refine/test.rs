use super::{
    super::super::{
        super::{Delaunay, Split},
        Boundary, Constraints,
        test::{delaunay, surface, tetrahedron, turned},
    },
    FacetReport, Facets, Refiner,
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
    let report = delaunay.refine_facets(&constraints, Facets::new().points(points));
    let refiner = Refiner::new(&delaunay, &constraints, Facets::new().points(0));
    assert!(refiner.segments.bad().is_empty());
    assert_eq!(refiner.over(&delaunay).len(), report.sharp + report.left);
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
        assert_eq!((report.sharp, report.left), (0, 0), "{report:?}");
        assert!(report.points + report.splits > 0);
    }
    Ok(())
}

#[test]
fn no_more_points_are_added_than_the_limit() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [8.0, 1.0, 1.0]));
    let (_, report) = refined(&solid, 3)?;
    assert!(report.points <= 3, "{report:?}");
    assert!(report.limited, "{report:?}");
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

fn wedge(degrees: f64) -> Watertight {
    let (sine, cosine) = degrees.to_radians().sin_cos();
    let points: Vec<[f64; 3]> = [0.0, 4.0]
        .iter()
        .flat_map(|&z| {
            [[0.0, 0.0], [10.0, 0.0], [10.0 * cosine, 10.0 * sine]].map(|[x, y]| [x, y, z])
        })
        .collect();
    surface(
        &points,
        &[
            [0, 2, 1],
            [3, 4, 5],
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [2, 0, 3],
            [2, 3, 5],
        ],
    )
}

fn spike(degrees: f64) -> Watertight {
    let (sine, cosine) = degrees.to_radians().sin_cos();
    let (x, y) = (10.0 * cosine, 10.0 * sine);
    surface(
        &[
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [x, y, 0.0],
            [x, y / 2.0, y],
        ],
        &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
}

#[test]
fn refinement_ends_at_sharp_corners_and_leaves_the_triangles_across_them()
-> Result<(), AssertionError> {
    let turn = Angle::radians(0.37);
    let beam = watertight(cuboid([0.0; 3], [8.0, 1.0, 1.0]));
    for solid in [
        turned(&beam, turn),
        wedge(10.0),
        wedge(1.0),
        turned(&wedge(1.0), turn),
        spike(10.0),
        turned(&spike(3.0), turn),
    ] {
        let (_, report) = refined(&solid, 10_000)?;
        assert!(report.sharp > 0, "{report:?}");
        assert_eq!(report.left, 0, "{report:?}");
        assert!(report.points + report.splits < 500, "{report:?}");
    }
    Ok(())
}
#[test]
fn a_center_that_rounding_cannot_tell_from_a_segment_is_not_placed() -> Result<(), AssertionError> {
    let solid = tetrahedron();
    let delaunay = delaunay(&solid)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let refiner = Refiner::new(&delaunay, &constraints, Facets::new().points(0));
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

#[test]
fn a_triangle_is_across_a_corner_that_is_sharp_where_its_ends_are_at_one_distance_from_it()
-> Result<(), AssertionError> {
    for (degrees, fractions, across) in [
        (10.0, [0.1, 0.1], true),
        (10.0, [0.1, 0.2], false),
        (70.0, [0.1, 0.1], false),
    ] {
        let solid = wedge(degrees);
        let mut delaunay = delaunay(&solid)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        let mut ends = [0; 2];
        for (index, fraction) in fractions.into_iter().enumerate() {
            let split = Split::Segment {
                ends: [0, index + 1],
                fraction,
            };
            let (node, cavity) = delaunay.place(split, 0)?;
            delaunay.fill(cavity);
            delaunay.put_finite_first();
            ends[index] = node;
        }
        let refiner = Refiner::new(&delaunay, &constraints, Facets::new().points(0));
        let [u, v] = ends;
        for triangle in [[u, v, 4], [4, u, v], [v, 4, u]] {
            assert_eq!(
                refiner.across(&delaunay, triangle),
                across,
                "{degrees} {fractions:?}"
            );
        }
    }
    Ok(())
}
