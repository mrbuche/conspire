use super::{
    super::{
        super::{Delaunay, Predicates, Split},
        Constraints,
        test::{bent, delaunay, schonhardt, surface, tetrahedron, torus, turned},
    },
    Boundary, ConformReport, Piece, on_shell, sharp_corners,
};
use crate::math::assert::AssertionError;
use crate::units::Angle;
use crate::{
    geometry::{
        Coordinate, Coordinates,
        delaunay::{DelaunayError, test::check},
        mesh::{
            Watertight,
            test::{cuboid, sphere, watertight},
        },
        predicates::orient3d,
    },
    math::{Quantity, Tensor},
    units::Length,
};
use core::cmp::Ordering;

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

fn empty_balls(delaunay: &Delaunay<3>) -> Result<(), AssertionError> {
    for element in 0..delaunay.elements {
        for &neighbor in delaunay.neighbors(element).iter() {
            if delaunay.infinite(neighbor).is_none() {
                let &opposite = delaunay
                    .nodes(neighbor)
                    .iter()
                    .find(|node| !delaunay.nodes(element).contains(node))
                    .ok_or("a neighbor has no node of its own")?;
                assert!(
                    !delaunay.conflicts(element, opposite, &delaunay.points[opposite]),
                    "{opposite} is in the ball of {element}"
                )
            }
        }
    }
    Ok(())
}

fn split(solid: &Watertight) -> Result<usize, AssertionError> {
    let mut delaunay = delaunay(solid)?;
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
    check(&delaunay)?;
    empty_balls(&delaunay)?;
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
    Ok(added)
}

#[test]
fn a_box_and_a_tetrahedron_with_a_right_corner_need_no_points() -> Result<(), AssertionError> {
    assert_eq!(split(&watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0])))?, 0);
    assert_eq!(split(&tetrahedron())?, 0);
    Ok(())
}

#[test]
fn a_segment_with_a_node_in_its_sphere_is_split() -> Result<(), AssertionError> {
    assert!(split(&blunt())? > 0);
    Ok(())
}

#[test]
fn a_segment_with_a_node_on_its_sphere_is_not_split() -> Result<(), AssertionError> {
    assert_eq!(split(&bent())?, 0);
    Ok(())
}

#[test]
fn a_turned_right_corner_needs_no_points_though_rounding_moves_it() -> Result<(), AssertionError> {
    for turn in 1..40 {
        let solid = turned(&tetrahedron(), Angle::radians(0.37 * turn as f64));
        assert_eq!(split(&solid)?, 0, "turn {turn}")
    }
    Ok(())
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
        let split = &corner + &(&other - &corner) * on_shell(&corner, &other);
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
fn surfaces_with_sharp_corners_have_their_segments_split_to_edges() -> Result<(), AssertionError> {
    assert!(split(&torus(12, 6))? < 1000);
    assert!(split(&schonhardt())? < 100);
    assert!(split(&watertight(sphere(5, 8, 1.0)))? < 1000);
    Ok(())
}

#[test]
fn the_shortest_part_of_a_segment_is_reported() -> Result<(), AssertionError> {
    let solid = torus(12, 6);
    let mut delaunay = delaunay(&solid)?;
    let segments = Constraints::of(solid.faces(), solid.mesh().coordinates()).segments;
    let points = solid.mesh().coordinates();
    let input = segments
        .iter()
        .map(|&[a, b]| (&points[a] - &points[b]).norm().value())
        .fold(f64::INFINITY, f64::min);
    let report = delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    assert!(report.unrecovered.is_empty());
    assert!(report.shortest > Quantity::new(input / 16.0));
    assert!(report.shortest < Quantity::new(input));
    Ok(())
}

#[test]
fn a_point_that_is_not_of_the_surface_splits_the_segments_it_encroaches()
-> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [1.0; 3]));
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([0.5, 0.1, 0.1].into())?;
    let report = delaunay.conform(&solid, Boundary::Exact, 1000)?;
    assert!(report.added > 0);
    assert!(report.unrecovered.is_empty());
    Ok(())
}

#[test]
fn a_surface_that_conforms_is_left_as_it_is() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [1.0; 3]));
    let mut delaunay = delaunay(&solid)?;
    assert_eq!(
        delaunay.conform(&solid, Boundary::Exact, 1000)?,
        ConformReport {
            added: 0,
            unrecovered: vec![],
            shortest: Length::meters(1.0)
        }
    );
    assert_eq!(delaunay.points().len(), 8);
    Ok(())
}

#[test]
fn a_segment_that_is_not_an_edge_is_unrecovered_until_it_is_split() -> Result<(), AssertionError> {
    let solid = schonhardt();
    let mut delaunay = delaunay(&solid)?;
    let missing = delaunay.conformity(&solid).segments;
    assert!(!missing.is_empty());
    let report = delaunay.conform(&solid, Boundary::Exact, 0)?;
    assert_eq!(report.added, 0);
    assert!(
        missing
            .iter()
            .all(|segment| report.unrecovered.contains(segment))
    );
    Ok(())
}

#[test]
fn the_limit_on_points_is_kept_and_what_it_leaves_is_reported() -> Result<(), AssertionError> {
    let solid = torus(12, 6);
    let mut limited = delaunay(&solid)?;
    let report = limited.conform(&solid, Boundary::Exact, 3)?;
    assert_eq!(report.added, 3);
    assert!(!report.unrecovered.is_empty());
    assert!(report.unrecovered.is_sorted_by(|a, b| a < b));
    check(&limited)?;
    assert_eq!(limited.points().len(), solid.mesh().coordinates().len() + 3);
    Ok(())
}

#[test]
fn keeping_only_features_is_not_supported_and_adds_nothing() -> Result<(), AssertionError> {
    let solid = torus(12, 6);
    let mut delaunay = delaunay(&solid)?;
    assert_eq!(
        delaunay.conform(&solid, Boundary::Features, 1000),
        Err(DelaunayError::Unsupported)
    );
    assert_eq!(delaunay.points().len(), solid.mesh().coordinates().len());
    Ok(())
}

#[test]
#[should_panic(expected = "the points do not begin with the nodes of the surface")]
fn a_triangulation_of_other_points_is_not_conformed() {
    let _ = delaunay(&tetrahedron()).unwrap().conform(
        &watertight(cuboid([0.0; 3], [1.0; 3])),
        Boundary::Exact,
        10,
    );
}

#[test]
fn a_split_point_is_exactly_on_its_segment_though_its_coordinates_are_not()
-> Result<(), AssertionError> {
    let solid = turned(&blunt(), Angle::radians(0.37));
    let mut delaunay = delaunay(&solid)?;
    let report = delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    assert!(report.added > 0);
    let points = delaunay.points();
    let inputs = solid.mesh().coordinates().len();
    let mut off = 0;
    for node in inputs..points.len() {
        let Some(Split::Segment { ends: [a, b], .. }) = delaunay.splits[node] else {
            return Err("an added point splits no segment".into());
        };
        (0..inputs).for_each(|other| {
            assert_eq!(
                delaunay.orient_nodes(|slot| {
                    let node = [a, b, node, other][slot];
                    (node, &points[node])
                }),
                Ordering::Equal
            );
            off += usize::from(
                orient3d(&points[a], &points[b], &points[node], &points[other]) != Ordering::Equal,
            );
        })
    }

    assert!(off > 0);
    empty_balls(&delaunay)?;
    Ok(())
}

#[test]
fn points_inserted_after_splitting_leave_the_triangulation_delaunay() -> Result<(), AssertionError>
{
    let solid = turned(&blunt(), Angle::radians(0.37));
    let mut delaunay = delaunay(&solid)?;
    delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    let points = delaunay.points();
    let inside: Vec<Coordinate<3>> = (0..delaunay.number_of_elements())
        .step_by(7)
        .map(|element| {
            delaunay
                .element(element)
                .iter()
                .fold(Coordinate::from([0.0; 3]), |sum, &node| {
                    sum + &points[node] * 0.25
                })
        })
        .collect();
    for point in inside.into_iter() {
        delaunay.insert(point)?;
    }

    check(&delaunay)?;
    empty_balls(&delaunay)?;
    Ok(())
}

#[test]
fn a_split_that_falls_on_a_point_is_not_made() -> Result<(), AssertionError> {
    let solid = blunt();
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([5.0, 0.0, 0.0].into())?;
    let report = delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    assert!(report.unrecovered.contains(&[0, 1]));
    (0..delaunay.points().len()).for_each(|node| {
        if let Some(&Some(Split::Segment { ends, fraction })) = delaunay.splits.get(node) {
            assert!(fraction > 0.0 && fraction < 1.0);
            let [a, b] = ends.map(|end| &delaunay.points()[end]);
            let point = a + &(b - a) * fraction;
            assert!((&point - &delaunay.points()[node]).norm().value() < 1e-12)
        }
    });
    assert!(delaunay.splits.len() <= delaunay.points().len());
    check(&delaunay)?;
    empty_balls(&delaunay)?;
    Ok(())
}

#[test]
fn a_split_measured_from_the_second_end_is_a_power_of_two_from_it() -> Result<(), AssertionError> {
    let solid = surface(
        &[
            [0.0, 0.0, 0.0],
            [3.5, 0.0, 0.0],
            [0.0, 3.5, 0.0],
            [0.0, 0.0, 3.5],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    );
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([1.75, 0.2, 0.2].into())?;
    let mut pieces: Vec<Piece> = Constraints::of(solid.faces(), solid.mesh().coordinates())
        .segments
        .into_iter()
        .map(|segment| Piece {
            ends: segment,
            segment,
        })
        .collect();
    assert_eq!(pieces[0].ends, [0, 1]);
    assert_eq!(delaunay.split_pieces(&mut pieces, 1), 1);
    let points = delaunay.points();
    assert_eq!((&points[1] - &points[5]).norm().value(), 2.0);
    Ok(())
}

#[test]
fn a_split_exactly_at_a_point_that_it_does_not_round_to_is_not_made() -> Result<(), AssertionError>
{
    let large = 2.0_f64.powi(53);
    let points: Vec<Coordinate<3>> = [
        [large, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [large / 2.0 - 0.5, 0.0, 0.0],
        [0.0, large, 0.0],
        [0.0, 0.0, large],
    ]
    .map(Into::into)
    .to_vec();
    let mut delaunay = Delaunay::try_from(Coordinates::from(points))?;
    let mut pieces = vec![Piece {
        ends: [0, 1],
        segment: [0, 1],
    }];
    assert_eq!(delaunay.split_pieces(&mut pieces, 10), 0);
    assert_eq!(delaunay.points().len(), 5);
    check(&delaunay)?;
    Ok(())
}

#[test]
fn a_second_call_goes_on_from_the_points_of_the_first() -> Result<(), AssertionError> {
    let solid = blunt();
    let mut once = delaunay(&solid)?;
    let whole = once.conform(&solid, Boundary::Exact, 10_000)?;
    assert!(whole.unrecovered.is_empty());
    let mut twice = delaunay(&solid)?;
    twice.conform(&solid, Boundary::Exact, 1)?;
    assert!(twice.points().len() < once.points().len());
    let finished = twice.conform(&solid, Boundary::Exact, 10_000)?;
    assert_eq!(finished.unrecovered, whole.unrecovered);
    assert_eq!(twice.points().len(), once.points().len());
    check(&twice)?;
    Ok(())
}

#[test]
fn a_point_at_a_split_is_refused_though_its_coordinates_are_not_those_of_the_split()
-> Result<(), AssertionError> {
    let (a, b) = (-0.025694002074975106, 0.010570679551968956);
    let middle = (a + b) * 0.5;
    assert_ne!(middle, a + (b - a) * 0.5);
    let points = [
        [a, 0.0, 0.0],
        [b, 0.0, 0.0],
        [a + (b - a) * 0.25, 0.01, 0.0],
        [a, 0.0, 0.04],
        [b, 0.0, 0.04],
        [a + (b - a) * 0.25, 0.01, 0.04],
    ];
    let solid = surface(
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
    );
    let mut delaunay = delaunay(&solid)?;
    delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    let split = (0..delaunay.points().len())
        .find(|&node| matches!(delaunay.splits.get(node), Some(&Some(Split::Segment { ends: [0, 1], fraction })) if fraction == 0.5))
        .ok_or("the segment was not split in half")?;
    let nodes = delaunay.points().len();
    let error = delaunay.insert([middle, 0.0, 0.0].into());
    assert_eq!(error, Err(DelaunayError::Duplicate([split, nodes])));
    assert_eq!(delaunay.points().len(), nodes);
    check(&delaunay)?;
    Ok(())
}

fn facet_points(
    solid: &Watertight,
    delaunay: &mut Delaunay<3>,
    weights: &[[f64; 2]],
) -> Vec<(usize, [usize; 3])> {
    let constraints = Constraints::of(
        &solid
            .mesh()
            .iter()
            .flat_map(|block| block.iter())
            .map(|face| [face[0], face[1], face[2]])
            .collect::<Vec<_>>(),
        solid.mesh().coordinates(),
    );
    let mut added = Vec::new();
    for &corners in constraints.facets.iter().flat_map(|facet| &facet.triangles) {
        for &weights in weights {
            if let Ok((node, cavity)) = delaunay.place(Split::Facet { corners, weights }, 0) {
                delaunay.fill(cavity);
                delaunay.put_finite_first();
                added.push((node, corners));
            }
        }
    }
    added
}

#[test]
fn points_placed_in_facets_are_exactly_in_their_planes() -> Result<(), AssertionError> {
    let solid = turned(&blunt(), Angle::radians(0.37));
    let mut delaunay = delaunay(&solid)?;
    delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    let segments = delaunay.grouped_splits().segments;
    let added = facet_points(
        &solid,
        &mut delaunay,
        &[[0.3, 0.3], [0.1, 0.7], [0.45, 0.05]],
    );
    assert!(!added.is_empty());
    let points = delaunay.points();
    let mut off = 0;
    added.iter().for_each(|&(node, [a, b, c])| {
        assert_eq!(
            delaunay.orient_nodes(|slot| {
                let node = [a, b, c, node][slot];
                (node, &points[node])
            }),
            Ordering::Equal
        );
        off += usize::from(
            orient3d(&points[a], &points[b], &points[c], &points[node]) != Ordering::Equal,
        );
    });
    assert!(off > 0);
    assert_eq!(delaunay.grouped_splits().segments, segments);
    check(&delaunay)?;
    empty_balls(&delaunay)?;
    Ok(())
}

#[test]
fn a_point_of_a_facet_that_is_where_a_node_is_is_not_placed() -> Result<(), AssertionError> {
    let solid = turned(&blunt(), Angle::radians(0.37));
    let mut delaunay = delaunay(&solid)?;
    let corners = [0, 1, 4];
    let mut differed = 0;
    for steps in 1..32 {
        let fraction = steps as f64 / 32.0;
        let (node, cavity) = delaunay.place(
            Split::Segment {
                ends: [1, 4],
                fraction,
            },
            0,
        )?;
        delaunay.fill(cavity);
        delaunay.put_finite_first();
        let nodes = delaunay.points().len();
        let within = Split::Facet {
            corners,
            weights: [1.0 - fraction, fraction],
        };
        let error = delaunay.place(within, 0).err();
        assert_eq!(error, Some(DelaunayError::Duplicate([node, nodes])));
        assert_eq!(delaunay.points().len(), nodes);
        assert_eq!(delaunay.splits.len(), nodes);
        let points = delaunay.points();
        let [a, b, c] = corners.map(|corner| &points[corner]);
        let rounded = &(a + &(b - a) * (1.0 - fraction)) + &((c - a) * fraction);
        differed += usize::from((0..3).any(|axis| rounded[axis] != points[node][axis]));
    }
    assert!(differed > 0);
    check(&delaunay)?;
    Ok(())
}
