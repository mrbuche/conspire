use super::Pending;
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
            test::coordinates,
            volume::test::{ball, criteria},
        },
        solid::SolidOracle,
    },
    hash::FxHashSet,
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

fn contents(pending: &Pending) -> (Facets, Cells) {
    let center = |center: &Coordinate<3>| [0, 1, 2].map(|axis| center[axis].value());
    (
        pending
            .facets
            .iter()
            .map(|(&pair, facet)| {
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
            .cells
            .iter()
            .map(|(&nodes, (radius, at))| (nodes, (*radius, center(at))))
            .collect(),
    )
}

fn round(
    delaunay: &mut Delaunay<3>,
    pending: &mut Pending,
    found: &mut Found,
    solid: &impl SolidOracle,
    surface: &SurfaceCriteria,
    forget: bool,
    (facets, cells): (usize, usize),
) -> usize {
    let points = delaunay.points.len();
    let (mut destroyed, mut hint) = (FxHashSet::default(), 0);
    let mut bad = pending.facets();
    largest_first(&mut bad);
    let mut added = delaunay.insert_centers(bad, facets, &mut destroyed, &mut hint);
    let mut bad = pending.cells();
    bad.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, nodes, center) in bad.into_iter().take(cells) {
        if destroyed.contains(&nodes) {
            continue;
        }
        let node = delaunay.points.len();
        delaunay.points.push(center);
        match delaunay.cavity(node, hint) {
            Ok(cavity) => {
                destroyed.extend(
                    cavity
                        .simplices
                        .iter()
                        .map(|&simplex| key(delaunay.nodes(simplex))),
                );
                hint = delaunay.fill(cavity);
                added += 1;
            }
            Err(_) => {
                delaunay.points.swap_remove(node);
            }
        }
    }
    delaunay.put_finite_first();
    pending.update(delaunay, solid, found, surface, &destroyed, points);
    if forget {
        found.forget(&destroyed);
    }
    added
}

fn is_what_a_scan_finds(
    solid: &impl SolidOracle,
    points: &[[f64; 3]],
    surface: &SurfaceCriteria,
    cells: Limits,
    rounds: usize,
    sizes: (usize, usize),
) {
    [false, true].into_iter().for_each(|forget| {
        let mut delaunay = Delaunay::try_from(coordinates(points)).unwrap();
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
                forget,
                sizes,
            );
            let scanned = Pending::scan(&delaunay, solid, &mut found, surface, cells);
            assert_eq!(contents(&pending), contents(&scanned));
            let live: FxHashSet<[usize; 4]> = (0..delaunay.elements)
                .map(|element| key(delaunay.nodes(element)))
                .collect();
            assert!(
                pending
                    .facets
                    .keys()
                    .flatten()
                    .chain(pending.cells.keys())
                    .all(|nodes| live.contains(nodes))
            );
        }
        assert!(total > rounds, "{total}");
    });
}

#[test]
fn what_is_pending_in_a_ball_is_what_a_scan_finds_after_facets_and_tetrahedra_are_inserted() {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    is_what_a_scan_finds(
        &ball(),
        &ball_points(),
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
        5,
        (12, 12),
    );
}

#[test]
fn what_is_pending_in_a_torus_is_what_a_scan_finds_after_facets_and_tetrahedra_are_inserted() {
    let wanted = criteria(0.15, 0.01, 2.0, 0.2, 0);
    is_what_a_scan_finds(
        &torus(),
        &torus_points(),
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
        5,
        (15, 15),
    );
}

#[test]
fn what_is_pending_is_what_a_scan_finds_when_only_facets_are_kept() {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    is_what_a_scan_finds(&ball(), &ball_points(), &wanted.surface, None, 5, (12, 0));
}

#[test]
fn a_scan_finds_the_bad_facets_and_tetrahedra_each_once() {
    let wanted = criteria(0.3, 0.01, 2.0, 0.4, 0);
    let delaunay = Delaunay::try_from(coordinates(&ball_points())).unwrap();
    let mut found = Found::default();
    let pending = Pending::scan(
        &delaunay,
        &ball(),
        &mut found,
        &wanted.surface,
        Some((wanted.ratio, wanted.size)),
    );
    let facets = delaunay
        .facets(&ball(), &mut found)
        .into_iter()
        .filter(|facet| delaunay.is_bad(facet, &wanted.surface))
        .count();
    let cells = delaunay.bad_cells(&wanted, &ball(), &mut found).len();
    assert!(facets > 10 && cells > 10, "{facets} {cells}");
    assert_eq!(
        (pending.facets().len(), pending.cells().len()),
        (facets, cells)
    );
    let none = Pending::scan(&delaunay, &ball(), &mut found, &wanted.surface, None);
    assert_eq!((none.facets().len(), none.cells().len()), (facets, 0));
}
