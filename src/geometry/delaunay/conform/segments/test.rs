use super::{
    super::{
        Constraints,
        test::{bent, delaunay, schonhardt, surface, tetrahedron, torus},
    },
    Boundary, ConformReport, Piece, on_shell, sharp_corners,
};
use crate::{
    geometry::{
        Coordinate,
        delaunay::{DelaunayError, test::check},
        mesh::{
            Watertight,
            test::{cuboid, sphere, watertight},
        },
    },
    math::{Quantity, Tensor},
    units::Length,
};

fn blunt() -> Watertight {
    let points: Vec<[f64; 3]> = [0.0, 4.0]
        .iter()
        .flat_map(|&z| {
            [[0.0, 0.0], [10.0, 0.0], [5.0, 1.0]]
                .iter()
                .map(move |&[x, y]| [x, y, z])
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

fn split(solid: &Watertight) -> usize {
    let mut delaunay = delaunay(solid);
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let mut pieces: Vec<Piece> = constraints
        .segments
        .iter()
        .map(|&segment| Piece {
            ends: segment,
            segment,
        })
        .collect();
    let before = delaunay.points().len();
    let added = delaunay.split_pieces(&mut pieces, 10_000);
    assert!(added < 10_000);
    assert_eq!(delaunay.points().len(), before + added);
    assert_eq!(pieces.len(), constraints.segments.len() + added);
    check(&delaunay);
    let points = delaunay.points();
    let length = |[a, b]: [usize; 2]| (&points[a] - &points[b]).norm().value();
    pieces.iter().for_each(|piece| {
        let [a, b] = piece.ends;
        assert!(
            (0..delaunay.number_of_elements()).any(|element| {
                let element = delaunay.element(element);
                element.contains(&a) && element.contains(&b)
            }),
            "{a} to {b} is not an edge"
        );
        let center = (&points[a] + &points[b]) * 0.5;
        let radius = length(piece.ends) / 2.0;
        points.iter().enumerate().for_each(|(node, point)| {
            if !piece.ends.contains(&node) {
                assert!(
                    (point - &center).norm().value() > radius * (1.0 - 1e-9),
                    "{node} is in the sphere of {a} to {b}"
                )
            }
        })
    });
    constraints.segments.iter().for_each(|&segment| {
        let parts: Vec<&Piece> = pieces
            .iter()
            .filter(|piece| piece.segment == segment)
            .collect();
        let whole = length(segment);
        let sum: f64 = parts.iter().map(|piece| length(piece.ends)).sum();
        assert!((sum - whole).abs() < 1e-12 * whole, "{segment:?}");
        parts.iter().flat_map(|piece| piece.ends).for_each(|node| {
            let off = length([segment[0], node]) + length([node, segment[1]]) - whole;
            assert!(off.abs() < 1e-12 * whole, "{node} is off {segment:?}")
        });
        let ends = |node| {
            parts
                .iter()
                .filter(|piece| piece.ends.contains(&node))
                .count()
        };
        parts.iter().flat_map(|piece| piece.ends).for_each(|node| {
            assert_eq!(
                ends(node),
                if segment.contains(&node) { 1 } else { 2 },
                "{node} in {segment:?}"
            )
        })
    });
    added
}

#[test]
fn a_box_and_a_tetrahedron_with_a_right_corner_need_no_points() {
    assert_eq!(split(&watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0]))), 0);
    assert_eq!(split(&tetrahedron()), 0);
}

#[test]
fn a_segment_with_a_node_in_its_sphere_is_split() {
    assert!(split(&blunt()) > 0);
}

#[test]
fn a_segment_with_a_node_on_its_sphere_is_not_split() {
    assert_eq!(split(&bent()), 0);
}

#[test]
fn a_turned_right_corner_needs_no_points_though_rounding_moves_it() {
    (1..40).for_each(|turn| {
        let (sine, cosine) = (0.37 * turn as f64).sin_cos();
        let points: Vec<[f64; 3]> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .iter()
        .map(|&[x, y, z]| {
            let (x, y) = (cosine * x - sine * y, sine * x + cosine * y);
            [x, cosine * y - sine * z, sine * y + cosine * z]
        })
        .collect();
        let solid = surface(&points, &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
        assert_eq!(split(&solid), 0, "turn {turn}")
    })
}

fn corners(solid: &Watertight) -> Vec<usize> {
    let pieces: Vec<Piece> = Constraints::of(solid.faces(), solid.mesh().coordinates())
        .segments
        .into_iter()
        .map(|segment| Piece {
            ends: segment,
            segment,
        })
        .collect();
    let mut corners: Vec<usize> = sharp_corners(&pieces, solid.mesh().coordinates())
        .into_iter()
        .collect();
    corners.sort_unstable();
    corners
}

#[test]
fn a_corner_is_sharp_where_segments_meet_at_less_than_a_right_angle() {
    assert_eq!(
        corners(&watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0]))),
        Vec::<usize>::new()
    );
    assert_eq!(corners(&tetrahedron()), [1, 2, 3]);
    assert_eq!(corners(&blunt()), [0, 1, 3, 4]);
}

#[test]
fn a_split_from_a_sharp_corner_is_a_power_of_two_from_it() {
    (1..200).for_each(|step| {
        let corner: Coordinate<3> = [0.3, -0.2, 0.1].into();
        let length = 0.013 * step as f64;
        let other: Coordinate<3> = [0.3 + 0.6 * length, -0.2, 0.1 + 0.8 * length].into();
        let split = on_shell(&corner, &other);
        let radius = (&split - &corner).norm().value();
        assert!(
            (radius.log2() - radius.log2().round()).abs() < 1e-9,
            "{radius}"
        );
        let fraction = radius / length;
        assert!(
            fraction > 1.0 / 3.0 - 1e-9 && fraction < 2.0 / 3.0 + 1e-9,
            "{fraction}"
        );
        let off = (&other - &split).norm().value() + radius - length;
        assert!(off.abs() < 1e-12, "{off}")
    })
}

#[test]
fn surfaces_with_sharp_corners_have_their_segments_split_to_edges() {
    assert!(split(&torus(12, 6)) < 1000);
    assert!(split(&schonhardt()) < 100);
    assert!(split(&watertight(sphere(5, 8, 1.0))) < 1000);
}

#[test]
fn the_shortest_part_of_a_segment_is_reported() {
    let solid = torus(12, 6);
    let mut delaunay = delaunay(&solid);
    let segments = Constraints::of(solid.faces(), solid.mesh().coordinates()).segments;
    let points = solid.mesh().coordinates();
    let input = segments
        .iter()
        .map(|&[a, b]| (&points[a] - &points[b]).norm().value())
        .fold(f64::INFINITY, f64::min);
    let report = delaunay.conform(&solid, Boundary::Exact, 10_000).unwrap();
    assert!(report.unrecovered.is_empty());
    assert!(report.shortest > Quantity::new(input / 16.0));
    assert!(report.shortest < Quantity::new(input));
}

#[test]
fn a_point_that_is_not_of_the_surface_splits_the_segments_it_encroaches() {
    let solid = watertight(cuboid([0.0; 3], [1.0; 3]));
    let mut delaunay = delaunay(&solid);
    delaunay.insert([0.5, 0.1, 0.1].into()).unwrap();
    let report = delaunay.conform(&solid, Boundary::Exact, 1000).unwrap();
    assert!(report.added > 0);
    assert!(report.unrecovered.is_empty());
}

#[test]
fn a_surface_that_conforms_is_left_as_it_is() {
    let solid = watertight(cuboid([0.0; 3], [1.0; 3]));
    let mut delaunay = delaunay(&solid);
    assert_eq!(
        delaunay.conform(&solid, Boundary::Exact, 1000).unwrap(),
        ConformReport {
            added: 0,
            unrecovered: vec![],
            shortest: Length::meters(1.0)
        }
    );
    assert_eq!(delaunay.points().len(), 8);
}

#[test]
fn a_segment_that_is_not_an_edge_is_unrecovered_until_it_is_split() {
    let solid = schonhardt();
    let mut delaunay = delaunay(&solid);
    let missing = delaunay.conformity(&solid).segments;
    assert!(!missing.is_empty());
    let report = delaunay.conform(&solid, Boundary::Exact, 0).unwrap();
    assert_eq!(report.added, 0);
    assert!(
        missing
            .iter()
            .all(|segment| report.unrecovered.contains(segment))
    );
}

#[test]
fn the_limit_on_points_is_kept_and_what_it_leaves_is_reported() {
    let solid = torus(12, 6);
    let mut limited = delaunay(&solid);
    let report = limited.conform(&solid, Boundary::Exact, 3).unwrap();
    assert_eq!(report.added, 3);
    assert!(!report.unrecovered.is_empty());
    assert!(report.unrecovered.is_sorted_by(|a, b| a < b));
    check(&limited);
    assert_eq!(limited.points().len(), solid.mesh().coordinates().len() + 3);
}

#[test]
fn keeping_only_features_is_not_supported_and_adds_nothing() {
    let solid = torus(12, 6);
    let mut delaunay = delaunay(&solid);
    assert_eq!(
        delaunay.conform(&solid, Boundary::Features, 1000),
        Err(DelaunayError::Unsupported)
    );
    assert_eq!(delaunay.points().len(), solid.mesh().coordinates().len());
}

#[test]
#[should_panic(expected = "the points do not begin with the nodes of the surface")]
fn a_triangulation_of_other_points_is_not_conformed() {
    let _ = delaunay(&tetrahedron()).conform(
        &watertight(cuboid([0.0; 3], [1.0; 3])),
        Boundary::Exact,
        10,
    );
}
