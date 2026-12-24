use super::super::{
    Delaunay, SurfaceCriteria, SurfaceFacet,
    carve::test::{boundary, even_torus, fibonacci, lattice},
    found::Found,
    quality::circumcenter_of,
    refine::key,
    test::coordinates,
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{Sphere, Torus},
        oracle::{Projection, SolidOracle, SurfaceOracle},
        predicates::test::Lcg,
    },
    math::{CrossProduct, Quantity, Tensor},
    units::{Angle, Length},
};
use alloc::collections::BTreeSet;
use core::{
    array::from_fn,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

pub(in super::super) fn torus() -> Result<Torus, AssertionError> {
    Ok(Torus::new(
        [0.0; 3].into(),
        Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(1.0),
        Length::meters(0.35),
    )?)
}

pub(in super::super) fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3)
        .map(|axis| (a[axis] - b[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_surface_facets_are_the_carved_boundary_but_for_the_hull_and_the_flat()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.07);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let found = delaunay.surface_facets(&torus);
    let facets: BTreeSet<[usize; 3]> = found.iter().map(|facet| facet.nodes).collect();
    assert_eq!(found.len(), facets.len());
    let faces_of = |simplices: Vec<usize>| -> BTreeSet<[usize; 3]> {
        simplices
            .into_iter()
            .flat_map(|simplex| {
                let slot = delaunay.infinite(simplex);
                (0..4)
                    .filter(move |&position| slot.is_none_or(|infinite| position == infinite))
                    .map(move |position| (simplex, position))
            })
            .map(|(simplex, position)| {
                let mut nodes: Vec<usize> = delaunay
                    .nodes(simplex)
                    .iter()
                    .enumerate()
                    .filter(|&(other, _)| other != position)
                    .map(|(_, &node)| node)
                    .collect();
                nodes.sort_unstable();
                [nodes[0], nodes[1], nodes[2]]
            })
            .collect()
    };
    let hull = faces_of((delaunay.elements..delaunay.len()).collect());
    let flat = faces_of(
        (0..delaunay.elements)
            .filter(|&element| circumcenter_of(&delaunay.vertices(element)).is_none())
            .collect(),
    );
    let carved = boundary(&delaunay.carve(&torus));
    assert!(facets.len() > 2000);
    assert!(facets.is_disjoint(&hull) && facets.is_disjoint(&flat));
    let left_out: BTreeSet<[usize; 3]> = carved.intersection(&(&hull | &flat)).copied().collect();
    assert!(!left_out.is_empty());
    assert_eq!(&facets | &left_out, carved);
    Ok(())
}

#[test]
fn the_ball_of_each_surface_facet_is_on_the_surface_through_its_nodes_and_empty()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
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
    Ok(())
}

#[test]
fn a_solid_that_holds_every_point_or_none_has_no_surface_facets() -> Result<(), AssertionError> {
    let all = Sphere::new([0.0; 3].into(), Length::meters(10.0))?;
    let none = Sphere::new([100.0; 3].into(), Length::meters(1.0))?;
    let mut points = fibonacci(100);
    points.extend(lattice(1.0, 0.5, |_| true));
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    assert!(delaunay.surface_facets(&all).is_empty());
    assert!(delaunay.surface_facets(&none).is_empty());
    Ok(())
}

pub(in super::super) fn position(delaunay: &Delaunay<3>, node: usize) -> [f64; 3] {
    from_fn(|axis| delaunay.points[node][axis].value())
}

pub(in super::super) fn angle(delaunay: &Delaunay<3>, facet: &SurfaceFacet) -> f64 {
    let [a, b, c] = facet.nodes.map(|node| position(delaunay, node));
    let sides = [distance(&b, &c), distance(&c, &a), distance(&a, &b)];
    (0..3)
        .map(|vertex| {
            let (j, k) = ((vertex + 1) % 3, (vertex + 2) % 3);
            ((sides[j].powi(2) + sides[k].powi(2) - sides[vertex].powi(2))
                / (2.0 * sides[j] * sides[k]))
                .acos()
                .to_degrees()
        })
        .fold(f64::INFINITY, f64::min)
}

pub(in super::super) fn offset(delaunay: &Delaunay<3>, facet: &SurfaceFacet) -> f64 {
    let [a, b, c] = facet.nodes.map(|node| position(delaunay, node));
    let (x, y, z) = (distance(&b, &c), distance(&c, &a), distance(&a, &b));
    let area = 0.25 * ((x + y + z) * (-x + y + z) * (x - y + z) * (x + y - z)).sqrt();
    let circle = x * y * z / (4.0 * area);
    (facet.radius.value().powi(2) - circle.powi(2))
        .max(0.0)
        .sqrt()
}

pub(in super::super) fn criteria(
    angle: f64,
    size: f64,
    distance: f64,
    points: usize,
) -> SurfaceCriteria {
    SurfaceCriteria::new(
        Angle::degrees(angle),
        Length::meters(size),
        Length::meters(distance),
        points,
    )
}

pub(in super::super) fn cube() -> impl Iterator<Item = [f64; 3]> {
    (0..8).map(|corner| from_fn(|axis| if corner >> axis & 1 == 1 { 3.0 } else { -3.0 }))
}

pub(in super::super) fn seed_ball() -> Vec<[f64; 3]> {
    let mut points = fibonacci(30);
    points.extend(cube());
    points
}

pub(in super::super) fn random_ball() -> Vec<[f64; 3]> {
    let mut random = Lcg(7);
    let mut points: Vec<[f64; 3]> = (0..24)
        .map(|_| {
            let point: [f64; 3] = from_fn(|_| 2.0 * random.unit() - 1.0);
            let length = distance(&point, &[0.0; 3]);
            point.map(|component| component / length)
        })
        .collect();
    points.extend(cube());
    points
}

#[test]
fn the_offset_of_a_surface_facet_is_the_distance_between_the_centers_of_its_circle_and_ball()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    delaunay.surface_facets(&torus).iter().for_each(|facet| {
        let wanted = offset(&delaunay, facet);
        assert!((facet.offset.value() - wanted).abs() < 1e-6 * facet.radius.value());
    });
    Ok(())
}

struct Asked<'a, S> {
    solid: &'a S,
    asked: Count,
}

impl<S: SolidOracle> SolidOracle for Asked<'_, S> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.solid.signed_distance(point)
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.asked.add();
        self.solid.inside(point)
    }
    fn crossing(
        &self,
        inside: &Coordinate<3>,
        outside: &Coordinate<3>,
        resolution: Quantity<Length>,
    ) -> Coordinate<3> {
        self.solid.crossing(inside, outside, resolution)
    }
}

impl<S: SolidOracle> SurfaceOracle for Asked<'_, S> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        self.solid.project(point)
    }
}

#[test]
fn the_solid_is_not_asked_where_a_circumcenter_is_on_the_line_of_the_ball_centers()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let asking = Asked {
        solid: &torus,
        asked: Count::new(0),
    };
    let mut found = Found::default();
    let facets = delaunay.facets(&asking, &mut found);
    let sides = found
        .sides
        .iter()
        .filter(|(_, side)| side.is_some())
        .count();
    assert!(facets.len() > 500, "{}", facets.len());
    assert_eq!(asking.asked.get(), sides);
    Ok(())
}

#[test]
fn the_solid_is_asked_where_a_circumcenter_is_a_little_off_the_line_of_the_ball_centers()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let facet = delaunay.surface_facets(&torus).remove(0);
    let [a, b, c] = facet.nodes.map(|node| &delaunay.points[node]);
    let (u, v) = (b - a, c - a);
    let normal = u.cross(&v).normalized();
    let off = u.normalized() * Length::meters(1e-9 * u.norm().value());
    let on = |distance: f64| &facet.center + &normal * Length::meters(distance);
    let (far, farther) = (on(10.0), on(-10.0));
    assert!(!torus.inside(&far) && !torus.inside(&farther));
    assert!(
        delaunay
            .surface_ball(&facet.nodes, &(&far + &off), &farther, &torus)
            .is_none()
    );
    Ok(())
}

#[test]
fn a_ball_is_not_found_where_the_surface_is_not_between_the_circumcenters()
-> Result<(), AssertionError> {
    let torus = torus()?;
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let facet = delaunay.surface_facets(&torus).remove(0);
    let (near, far, farther): (Coordinate<3>, Coordinate<3>, Coordinate<3>) = (
        [0.0, 0.0, 0.0].into(),
        [8.0, 8.0, 8.0].into(),
        [9.0, 9.0, 9.0].into(),
    );
    assert!(
        delaunay
            .surface_ball(&facet.nodes, &far, &farther, &torus)
            .is_none()
    );
    assert!(
        delaunay
            .surface_ball(&facet.nodes, &near, &near, &torus)
            .is_none()
    );
    Ok(())
}

pub(in super::super) struct Counting<'a, S> {
    pub(in super::super) solid: &'a S,
    pub(in super::super) asked: Count,
}

impl<S: SolidOracle> SolidOracle for Counting<'_, S> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.solid.signed_distance(point)
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.asked.add();
        self.solid.inside(point)
    }
}

impl<S: SolidOracle> SurfaceOracle for Counting<'_, S> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        self.solid.project(point)
    }
}

pub(in super::super) fn the_same(
    found: &[SurfaceFacet],
    expected: &[SurfaceFacet],
    tolerance: f64,
) {
    assert_eq!(found.len(), expected.len());
    found.iter().zip(expected).for_each(|(a, b)| {
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.slots, b.slots);
        let limit = tolerance * b.radius.value();
        assert!((&a.center - &b.center).norm().value() <= limit);
        assert!((a.radius - b.radius).abs().value() <= limit);
        assert!((a.offset - b.offset).abs().value() <= limit);
    })
}

pub(in super::super) fn fingerprint(delaunay: &Delaunay<3>) -> (usize, usize, u64) {
    let hash = |hash: u64, bits: u64| (hash ^ bits).wrapping_mul(0x100_0000_01b3);
    let mut tetrahedra: Vec<[usize; 4]> = (0..delaunay.elements)
        .map(|element| key(delaunay.nodes(element)))
        .collect();
    tetrahedra.sort_unstable();
    let points = (0..delaunay.points.len())
        .flat_map(|node| (0..3).map(move |axis| (node, axis)))
        .fold(0xcbf2_9ce4_8422_2325, |sum, (node, axis)| {
            hash(sum, delaunay.points[node][axis].value().to_bits())
        });
    let sum = tetrahedra
        .iter()
        .flatten()
        .fold(points, |sum, &node| hash(sum, node as u64));
    (delaunay.points.len(), tetrahedra.len(), sum)
}

#[derive(Default)]
pub(in super::super) struct Count(AtomicUsize);

impl Count {
    pub(in super::super) fn new(count: usize) -> Self {
        Self(AtomicUsize::new(count))
    }
    pub(in super::super) fn get(&self) -> usize {
        self.0.load(Relaxed)
    }
    pub(in super::super) fn add(&self) {
        self.0.fetch_add(1, Relaxed);
    }
}
