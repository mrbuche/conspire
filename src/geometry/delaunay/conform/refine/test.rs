use super::super::super::quality::circumcenter_of;
use super::super::{
    super::{Delaunay, face, test::check},
    Boundary, Constraints,
    test::{bent, delaunay, schonhardt, slit, torus, unused_nodes},
};
use super::{Interior, InteriorReport, Sizing};
use crate::{
    geometry::{
        Coordinate,
        mesh::{
            Watertight,
            test::{solid, sphere},
        },
    },
    hash::FxHashSet,
    math::{CrossProduct, Quantity, Tensor, assert::AssertionError},
    units::Length,
};
use alloc::collections::BTreeSet;
use core::cmp::Ordering;

const SETTINGS: Interior = Interior {
    ratio: 1.4,
    spacing: 0.7,
    points: 100_000,
    rounds: 40,
    size: Sizing::Surface,
};

type Prepared = (Delaunay<3>, FxHashSet<[usize; 3]>, Vec<Quantity<Length>>);

fn prepared(solid: &Watertight) -> Result<Prepared, AssertionError> {
    let mut delaunay = delaunay(solid)?;
    delaunay.conform(solid, Boundary::Exact, 20_000)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    delaunay.recover(&constraints)?;
    let walls = delaunay.walls(&constraints);
    let sizes = delaunay.nodal_sizes(&walls);
    Ok((delaunay, walls, sizes))
}

fn ball() -> Result<Watertight, AssertionError> {
    Ok(sphere(10, 20, 1.0).try_into()?)
}

fn rough() -> Result<Watertight, AssertionError> {
    Ok(sphere(5, 10, 1.0).try_into()?)
}

fn refinable() -> Result<Vec<Watertight>, AssertionError> {
    Ok(vec![ball()?, rough()?, torus(16, 8), torus(24, 6)])
}

fn solids() -> Result<Vec<Watertight>, AssertionError> {
    Ok(vec![
        ball()?,
        rough()?,
        torus(16, 8),
        torus(24, 6),
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        solid([0.0; 3], [1.0, 2.0, 3.0]),
    ])
}

fn inside_volume(delaunay: &Delaunay<3>, walls: &FxHashSet<[usize; 3]>) -> (f64, bool) {
    let inside = delaunay.enclosed(&delaunay.marks(walls));
    let mut total = 0.0;
    for element in (0..delaunay.elements).filter(|&element| inside[element]) {
        let [a, b, c, d] = delaunay
            .element(element)
            .map(|node| &delaunay.points()[node]);
        total += ((b - a).cross(&(c - a)) * (d - a)).value() / 6.0;
    }
    let turns: Vec<Ordering> = (0..delaunay.elements)
        .map(|element| {
            let nodes = delaunay.nodes(element);
            delaunay.orientation(element, 0, nodes[0], &delaunay.points()[nodes[0]])
        })
        .collect();
    (
        total,
        turns[0] != Ordering::Equal && turns.iter().all(|&turn| turn == turns[0]),
    )
}

#[test]
fn the_size_at_a_node_is_the_mean_length_of_the_edges_of_walls_that_meet_there()
-> Result<(), AssertionError> {
    for solid in solids()? {
        let (delaunay, walls, sizes) = prepared(&solid)?;
        assert_eq!(sizes.len(), delaunay.points().len());
        let edges: BTreeSet<[usize; 2]> = walls
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [a, c]])
            .collect();
        for (node, size) in sizes.iter().enumerate() {
            let lengths: Vec<f64> = edges
                .iter()
                .filter(|edge| edge.contains(&node))
                .map(|&[a, b]| {
                    (&delaunay.points()[a] - &delaunay.points()[b])
                        .norm()
                        .value()
                })
                .collect();
            let mean = lengths.iter().sum::<f64>() / lengths.len().max(1) as f64;
            assert!((size.value() - mean).abs() < 1e-12 * (1.0 + mean));
        }
    }
    Ok(())
}

fn kept(
    delaunay: &Delaunay<3>,
    walls: &FxHashSet<[usize; 3]>,
    volume: f64,
) -> Result<(), AssertionError> {
    check(delaunay)?;
    let (after, same) = inside_volume(delaunay, walls);
    assert!((after - volume).abs() < 1e-9 * volume, "{after} {volume}");
    assert!(same);
    assert_eq!(unused_nodes(delaunay), 0);
    let faces: FxHashSet<[usize; 3]> = (0..delaunay.len())
        .filter(|&element| delaunay.alive(element))
        .flat_map(|element| (0..4).map(move |slot| (element, slot)))
        .map(|(element, slot)| face(delaunay.nodes(element), slot))
        .collect();
    assert!(walls.iter().all(|wall| faces.contains(wall)));
    Ok(())
}

#[test]
fn tetrahedra_that_are_too_large_are_refined_and_the_walls_and_the_volume_stay()
-> Result<(), AssertionError> {
    let (mut added, mut improved) = (0, 0);
    for solid in refinable()? {
        let (mut delaunay, walls, mut sizes) = prepared(&solid)?;
        let (volume, same) = inside_volume(&delaunay, &walls);
        assert!(same);
        let before = delaunay.too_large(&walls, &sizes, SETTINGS.ratio).len();
        let refined = delaunay.refine_inside(&walls, &mut sizes, SETTINGS);
        assert!(refined.rounds > 0 && refined.added > 0);
        kept(&delaunay, &walls, volume)?;
        assert_eq!(sizes.len(), delaunay.points().len());
        assert_eq!(
            refined.left,
            delaunay.too_large(&walls, &sizes, SETTINGS.ratio).len()
        );
        assert_eq!(
            delaunay.points().len(),
            solid.mesh().coordinates().len()
                + delaunay
                    .grouped_splits()
                    .segments
                    .values()
                    .map(Vec::len)
                    .sum::<usize>()
                + refined.added
        );
        added += refined.added;
        improved += usize::from(refined.left < before);
    }
    assert!(added > 50, "{added}");
    assert!(improved > 2, "{improved}");
    Ok(())
}

#[test]
fn centers_that_are_refused_leave_the_mesh_as_it_was_and_are_passed_over()
-> Result<(), AssertionError> {
    let (mut delaunay, walls, _) = prepared(&ball()?)?;
    let (volume, _) = inside_volume(&delaunay, &walls);
    let settings = Interior {
        size: Sizing::Uniform(Length::meters(0.05)),
        points: 20_000,
        ..SETTINGS
    };
    let mut sizes = settings.sizes(&delaunay, &walls);
    let refined = delaunay.refine_inside(&walls, &mut sizes, settings);
    println!("{refined:?}");
    kept(&delaunay, &walls, volume)?;
    assert!(refined.added > 1_000, "{refined:?}");
    assert!(refined.outside > 100, "{refined:?}");
    assert!(refined.passed_over > refined.outside, "{refined:?}");
    assert!(refined.left > 0 && !refined.limited, "{refined:?}");
    Ok(())
}

#[test]
fn a_run_that_the_refusals_stop_is_not_said_to_be_limited() -> Result<(), AssertionError> {
    let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
    let refined = delaunay.refine_inside(
        &walls,
        &mut sizes,
        Interior {
            rounds: 1,
            spacing: 100.0,
            ..SETTINGS
        },
    );
    assert!(refined.added == 0 && refined.too_near > 0 && refined.left > 0);
    assert!(!refined.limited);
    Ok(())
}

#[test]
fn the_size_at_a_point_added_is_interpolated_where_it_is() -> Result<(), AssertionError> {
    let graded = |point: &Coordinate<3>| {
        Length::meters(0.2 + 0.1 * point[0].value() + 0.05 * point[1].value())
    };
    let (mut delaunay, walls, _) = prepared(&ball()?)?;
    let before = delaunay.points().len();
    let mut sizes: Vec<_> = delaunay.points().iter().map(graded).collect();
    let refined = delaunay.refine_inside(&walls, &mut sizes, SETTINGS);
    assert!(refined.added > 100, "{refined:?}");
    for (point, size) in delaunay.points().iter().zip(&sizes).skip(before) {
        assert!((size.value() - graded(point).value()).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn refinement_is_the_same_each_time() -> Result<(), AssertionError> {
    let results: Result<Vec<(InteriorReport, Vec<f64>)>, AssertionError> = (0..2)
        .map(|_| {
            let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
            let refined = delaunay.refine_inside(&walls, &mut sizes, SETTINGS);
            let points = delaunay
                .points()
                .iter()
                .flat_map(|point| (0..3).map(|axis| point[axis].value()))
                .collect();
            Ok((refined, points))
        })
        .collect();
    let results = results?;
    assert_eq!(results[0], results[1]);
    assert!(results[0].0.added > 0);
    Ok(())
}

#[test]
fn the_points_and_the_rounds_are_limited() -> Result<(), AssertionError> {
    let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
    let few = delaunay.refine_inside(
        &walls,
        &mut sizes,
        Interior {
            points: 3,
            ..SETTINGS
        },
    );
    assert_eq!(few.added, 3);
    assert!(few.limited);
    let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
    let once = delaunay.refine_inside(
        &walls,
        &mut sizes,
        Interior {
            rounds: 1,
            ..SETTINGS
        },
    );
    assert_eq!(once.rounds, 1);
    assert!(once.added > 0 && once.limited);
    Ok(())
}

#[test]
fn no_point_is_added_where_a_node_is_nearer_than_the_spacing() -> Result<(), AssertionError> {
    let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
    let refined = delaunay.refine_inside(
        &walls,
        &mut sizes,
        Interior {
            spacing: 100.0,
            ..SETTINGS
        },
    );
    assert_eq!(refined.added, 0);
    assert!(refined.too_near > 0);
    Ok(())
}

#[test]
fn a_tetrahedron_that_was_refused_is_passed_over_in_the_rounds_after() -> Result<(), AssertionError>
{
    let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
    let refined = delaunay.refine_inside(
        &walls,
        &mut sizes,
        Interior {
            spacing: 1.5,
            ..SETTINGS
        },
    );
    check(&delaunay)?;
    assert!(refined.added > 100 && refined.too_near > 100 && refined.rounds > 3);
    assert!(refined.passed_over > refined.too_near, "{refined:?}");
    assert!(
        refined.too_near <= refined.left + refined.added * 2,
        "{refined:?}"
    );
    let (volume, same) = inside_volume(&delaunay, &walls);
    assert!(same && volume > 0.0);
    Ok(())
}

#[test]
fn the_tetrahedron_that_is_the_most_too_large_is_refined_first() -> Result<(), AssertionError> {
    let (mut delaunay, walls, mut sizes) = prepared(&ball()?)?;
    let worst = delaunay
        .too_large(&walls, &sizes, SETTINGS.ratio)
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)))
        .map(|(_, element)| element)
        .ok_or_else(|| AssertionError::from("nothing is too large"))?;
    let center = circumcenter_of(&delaunay.vertices(worst))
        .ok_or_else(|| AssertionError::from("no center"))?;
    let refined = delaunay.refine_inside(
        &walls,
        &mut sizes,
        Interior {
            points: 1,
            ..SETTINGS
        },
    );
    assert_eq!(refined.added, 1);
    let added = &delaunay.points()[delaunay.points().len() - 1];
    assert!((0..3).all(|axis| added[axis].value() == center[axis].value()));
    Ok(())
}
