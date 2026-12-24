use super::Pending;
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinate,
        delaunay::{
            Delaunay, SurfaceCriteria,
            carve::test::{even_torus, fibonacci},
            found::Found,
            refine::key,
            surface::{
                largest_first,
                test::{cube, torus},
            },
            test::{coordinates, slots},
            volume::test::{ball, criteria},
        },
        oracle::SolidOracle,
    },
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use alloc::collections::BTreeMap;

type Limits = Option<(f64, Quantity<Length>)>;
type Facets = BTreeMap<[[usize; 4]; 2], ([usize; 3], [f64; 3], f64, f64)>;
type Cells = BTreeMap<[usize; 4], (f64, [f64; 3])>;

fn ball_points() -> Vec<[f64; 3]> {
    let mut points = fibonacci(150);
    points.extend(cube());
    points
}

fn torus_points() -> Vec<[f64; 3]> {
    let mut points = even_torus(1.0, 0.35, 0.35);
    points.extend(cube());
    points
}

fn contents(delaunay: &Delaunay<3>, pending: &Pending) -> (Facets, Cells) {
    let center = |center: &Coordinate<3>| [0, 1, 2].map(|axis| center[axis].value());
    (
        pending
            .facets(delaunay)
            .iter()
            .map(|facet| {
                let mut pair = facet.slots.map(|(slot, _)| key(delaunay.nodes(slot)));
                pair.sort_unstable();
                (
                    pair,
                    (
                        facet.nodes,
                        center(&facet.center),
                        facet.radius.value(),
                        facet.offset.value(),
                    ),
                )
            })
            .collect(),
        pending
            .cells(delaunay)
            .iter()
            .map(|(radius, nodes, at, _)| (*nodes, (*radius, center(at))))
            .collect(),
    )
}

fn round(
    delaunay: &mut Delaunay<3>,
    pending: &mut Pending,
    found: &mut Found,
    solid: &impl SolidOracle,
    surface: &SurfaceCriteria,
    (facets, cells): (usize, usize),
) -> usize {
    let mut hint = 0;
    let mut bad = pending.facets(delaunay);
    largest_first(&mut bad);
    let mut added = delaunay.insert_centers(bad, facets, &mut hint);
    let mut bad = pending.cells(delaunay);
    bad.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, _, center, slot) in bad.into_iter().take(cells) {
        if !delaunay.current(&[slot]) {
            continue;
        }
        let node = delaunay.points.len();
        delaunay.points.push(center);
        match delaunay.cavity(node, hint) {
            Ok(cavity) => {
                hint = delaunay.fill(cavity);
                added += 1;
            }
            Err(_) => {
                delaunay.points.swap_remove(node);
            }
        }
    }
    pending.update(delaunay, solid, found, surface);
    added
}

fn is_what_a_scan_finds(
    solid: &impl SolidOracle,
    points: &[[f64; 3]],
    surface: &SurfaceCriteria,
    cells: Limits,
    rounds: usize,
    sizes: (usize, usize),
) -> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(points))?;
    let mut found = Found::default();
    let mut pending = Pending::scan(&delaunay, solid, &mut found, surface, cells);
    let mut total = 0;
    for _ in 0..rounds {
        total += round(
            &mut delaunay,
            &mut pending,
            &mut found,
            solid,
            surface,
            sizes,
        );
        slots(&delaunay);
        let scanned = Pending::scan(&delaunay, solid, &mut Found::default(), surface, cells);
        assert_eq!(contents(&delaunay, &pending), contents(&delaunay, &scanned));
        assert!(
            pending
                .facets
                .values()
                .all(|facet| delaunay.current(&facet.slots))
        );
        assert!(
            pending
                .cells
                .iter()
                .all(|(&slot, &(generation, _))| delaunay.current(&[(slot, generation)]))
        );
    }
    assert!(total > rounds, "{total}");
    Ok(())
}

#[test]
fn what_is_pending_in_a_ball_is_what_a_scan_finds_after_facets_and_tetrahedra_are_inserted()
-> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    is_what_a_scan_finds(
        &ball()?,
        &ball_points(),
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
        5,
        (12, 12),
    )?;
    Ok(())
}

#[test]
fn what_is_pending_in_a_torus_is_what_a_scan_finds_after_facets_and_tetrahedra_are_inserted()
-> Result<(), AssertionError> {
    let wanted = criteria(0.15, 0.01, 2.0, 0.2, 0);
    is_what_a_scan_finds(
        &torus()?,
        &torus_points(),
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
        5,
        (15, 15),
    )?;
    Ok(())
}

#[test]
fn what_is_pending_is_what_a_scan_finds_when_only_facets_are_kept() -> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    is_what_a_scan_finds(&ball()?, &ball_points(), &wanted.surface, None, 5, (12, 0))?;
    Ok(())
}

#[test]
fn a_scan_finds_the_bad_facets_and_tetrahedra_each_once() -> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    let delaunay = Delaunay::try_from(coordinates(&ball_points()))?;
    let mut found = Found::default();
    let pending = Pending::scan(
        &delaunay,
        &ball()?,
        &mut found,
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
    );
    let facets = delaunay
        .facets(&ball()?, &mut found)
        .into_iter()
        .filter(|facet| delaunay.is_bad(facet, &wanted.surface))
        .count();
    let cells = delaunay.bad_cells(&wanted, &ball()?, &mut found).len();
    assert!(facets > 10 && cells > 10, "{facets} {cells}");
    assert_eq!(
        (
            pending.facets(&delaunay).len(),
            pending.cells(&delaunay).len()
        ),
        (facets, cells)
    );
    let none = Pending::scan(&delaunay, &ball()?, &mut found, &wanted.surface, None);
    assert_eq!(
        (none.facets(&delaunay).len(), none.cells(&delaunay).len()),
        (facets, 0)
    );
    Ok(())
}

#[test]
fn what_an_insertion_replaced_is_not_returned_as_pending_before_it_is_updated()
-> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    let mut delaunay = Delaunay::try_from(coordinates(&ball_points()))?;
    let mut found = Found::default();
    let pending = Pending::scan(
        &delaunay,
        &ball()?,
        &mut found,
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
    );
    let mut bad = pending.facets(&delaunay);
    largest_first(&mut bad);
    let (facets, cells) = (bad.len(), pending.cells(&delaunay).len());
    assert!(delaunay.insert_centers(bad, 1, &mut 0) == 1);
    assert_eq!(pending.facets.len(), facets);
    assert!(pending.facets(&delaunay).len() < facets);
    assert!(
        pending
            .facets(&delaunay)
            .iter()
            .all(|facet| delaunay.current(&facet.slots))
    );
    assert!(pending.cells(&delaunay).len() <= cells);
    assert!(
        pending
            .cells(&delaunay)
            .iter()
            .all(|&(.., slot)| delaunay.current(&[slot]))
    );
    Ok(())
}
