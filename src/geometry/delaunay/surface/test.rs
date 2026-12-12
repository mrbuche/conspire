use super::super::{
    Delaunay,
    carve::test::{boundary, even_torus, fibonacci, lattice},
    test::coordinates,
};
use crate::{
    geometry::{
        Direction,
        csg::{Sphere, Torus},
        solid::SolidOracle,
    },
    units::Length,
};
use alloc::collections::BTreeSet;
use core::array::from_fn;

fn torus() -> Torus {
    Torus::new(
        [0.0; 3].into(),
        Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(1.0),
        Length::meters(0.35),
    )
    .unwrap()
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3)
        .map(|axis| (a[axis] - b[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_surface_facets_are_the_faces_of_the_carved_boundary_that_are_not_on_the_hull() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.07);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let found = delaunay.surface_facets(&torus);
    let facets: BTreeSet<[usize; 3]> = found.iter().map(|facet| facet.nodes).collect();
    assert_eq!(found.len(), facets.len());
    let hull: BTreeSet<[usize; 3]> = (delaunay.elements..delaunay.len())
        .map(|simplex| {
            let slot = delaunay.infinite(simplex).unwrap();
            let mut nodes: Vec<usize> = delaunay
                .nodes(simplex)
                .iter()
                .enumerate()
                .filter(|&(position, _)| position != slot)
                .map(|(_, &node)| node)
                .collect();
            nodes.sort_unstable();
            [nodes[0], nodes[1], nodes[2]]
        })
        .collect();
    let carved = boundary(&delaunay.carve(&torus));
    assert!(facets.len() > 2000);
    assert!(facets.is_disjoint(&hull));
    let on_hull: BTreeSet<[usize; 3]> = carved.intersection(&hull).copied().collect();
    assert!(!on_hull.is_empty());
    assert_eq!(&facets | &on_hull, carved);
}

#[test]
fn the_ball_of_each_surface_facet_is_on_the_surface_through_its_nodes_and_empty() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let facets = delaunay.surface_facets(&torus);
    assert!(facets.len() > 900);
    facets.iter().for_each(|facet| {
        let radius = facet.radius.value();
        let center: [f64; 3] = from_fn(|axis| facet.center[axis].value());
        assert!(torus.signed_distance(&facet.center).value().abs() < 1e-8 * radius);
        facet.nodes.iter().for_each(|&node| {
            assert!((distance(&center, &points[node]) - radius).abs() < 1e-6 * radius)
        });
        let nearest = points
            .iter()
            .map(|point| distance(&center, point))
            .fold(f64::INFINITY, f64::min);
        assert!(
            nearest > radius * (1.0 - 1e-6),
            "{nearest} against {radius}"
        );
    });
}

#[test]
fn a_solid_that_holds_every_point_or_none_has_no_surface_facets() {
    let all = Sphere::new([0.0; 3].into(), Length::meters(10.0)).unwrap();
    let none = Sphere::new([100.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut points = fibonacci(100);
    points.extend(lattice(1.0, 0.5, |_| true));
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    assert!(delaunay.surface_facets(&all).is_empty());
    assert!(delaunay.surface_facets(&none).is_empty());
}
