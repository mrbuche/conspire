use super::super::{
    Delaunay, SurfaceCriteria, SurfaceFacet,
    carve::test::{boundary, even_torus, fibonacci, lattice, volume},
    surface::{Found, circumcenter_of},
    test::{check, coordinates},
};
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{Sphere, Torus},
        predicates::test::Lcg,
        solid::{Projection, SolidOracle},
    },
    hash::FxHashSet,
    math::{Quantity, Tensor},
    units::Length,
};
use alloc::collections::BTreeSet;
use core::{array::from_fn, cell::Cell, f64::consts::PI};

pub(in super::super) fn torus() -> Torus {
    Torus::new(
        [0.0; 3].into(),
        Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(1.0),
        Length::meters(0.35),
    )
    .unwrap()
}

pub(in super::super) fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3)
        .map(|axis| (a[axis] - b[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_surface_facets_are_the_carved_boundary_but_for_the_hull_and_the_flat() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.07);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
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

fn offset(delaunay: &Delaunay<3>, facet: &SurfaceFacet) -> f64 {
    let [a, b, c] = facet.nodes.map(|node| position(delaunay, node));
    let (x, y, z) = (distance(&b, &c), distance(&c, &a), distance(&a, &b));
    let area = 0.25 * ((x + y + z) * (-x + y + z) * (x - y + z) * (x + y - z)).sqrt();
    let circle = x * y * z / (4.0 * area);
    (facet.radius.value().powi(2) - circle.powi(2))
        .max(0.0)
        .sqrt()
}

fn criteria(angle: f64, size: f64, distance: f64, points: usize) -> SurfaceCriteria {
    SurfaceCriteria::new(
        angle,
        Length::meters(size),
        Length::meters(distance),
        points,
    )
}

pub(in super::super) fn cube() -> impl Iterator<Item = [f64; 3]> {
    (0..8).map(|corner| from_fn(|axis| if corner >> axis & 1 == 1 { 3.0 } else { -3.0 }))
}

fn seed_ball() -> Vec<[f64; 3]> {
    let mut points = fibonacci(30);
    points.extend(cube());
    points
}

fn random_ball() -> Vec<[f64; 3]> {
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
fn the_offset_of_a_surface_facet_is_the_distance_between_the_centers_of_its_circle_and_ball() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    delaunay.surface_facets(&torus).iter().for_each(|facet| {
        let wanted = offset(&delaunay, facet);
        assert!((facet.offset.value() - wanted).abs() < 1e-6 * facet.radius.value());
    });
}

#[test]
fn a_limit_on_the_size_of_the_balls_is_met_by_points_on_the_surface() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let points = seed_ball();
    let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .any(|facet| facet.radius.value() > 0.3)
    );
    let report = delaunay.refine_surface(&ball, &criteria(0.0, 0.3, f64::INFINITY, 10_000));
    check(&delaunay);
    assert_eq!(report.bad, 0);
    assert!(report.added > 20);
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .all(|facet| facet.radius.value() <= 0.3)
    );
    (points.len()..delaunay.points.len()).for_each(|node| {
        let point = delaunay.points[node].clone();
        assert!(ball.signed_distance(&point).value().abs() < 1e-8)
    });
}

#[test]
fn a_limit_on_the_angles_of_the_facets_is_met() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut delaunay = Delaunay::try_from(coordinates(&random_ball())).unwrap();
    assert!(
        delaunay
            .surface_facets(&ball)
            .iter()
            .any(|facet| angle(&delaunay, facet) < 25.0)
    );
    let report =
        delaunay.refine_surface(&ball, &criteria(25.0, f64::INFINITY, f64::INFINITY, 10_000));
    check(&delaunay);
    assert_eq!(report.bad, 0);
    assert!(report.added > 0);
    delaunay
        .surface_facets(&ball)
        .iter()
        .for_each(|facet| assert!(angle(&delaunay, facet) >= 25.0 - 1e-9));
}

#[test]
fn a_limit_on_how_far_the_surface_is_from_the_facets_is_met() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut delaunay = Delaunay::try_from(coordinates(&seed_ball())).unwrap();
    let report = delaunay.refine_surface(&ball, &criteria(0.0, f64::INFINITY, 0.02, 10_000));
    check(&delaunay);
    assert_eq!(report.bad, 0);
    assert!(report.added > 20);
    delaunay
        .surface_facets(&ball)
        .iter()
        .for_each(|facet| assert!(offset(&delaunay, facet) <= 0.02 * (1.0 + 1e-6)));
}

#[test]
fn a_torus_is_meshed_to_its_volume_from_a_coarse_sample() {
    let torus = torus();
    let mut points = even_torus(1.0, 0.35, 0.35);
    points.extend(
        (0..8).map(|corner| from_fn(|axis| if corner >> axis & 1 == 1 { 3.0 } else { -3.0 })),
    );
    let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let report = delaunay.refine_surface(&torus, &criteria(25.0, 0.15, 0.01, 20_000));
    check(&delaunay);
    assert_eq!(report.bad, 0, "{report:?}");
    let found = volume(&delaunay.carve(&torus));
    let wanted = 2.0 * PI.powi(2) * 1.0 * 0.35 * 0.35;
    assert!(
        ((found - wanted) / wanted).abs() < 0.02,
        "{found} against {wanted} {report:?}"
    );
}

#[test]
fn the_limits_on_points_and_rounds_are_kept() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut delaunay = Delaunay::try_from(coordinates(&seed_ball())).unwrap();
    let report = delaunay.refine_surface(&ball, &criteria(25.0, 0.1, 0.01, 10));
    assert_eq!((report.added, report.bad > 0), (10, true));
    let mut delaunay = Delaunay::try_from(coordinates(&seed_ball())).unwrap();
    let mut settings = criteria(25.0, 0.1, 0.01, 10_000);
    settings.rounds = 1;
    let report = delaunay.refine_surface(&ball, &settings);
    assert_eq!((report.rounds, report.bad > 0), (1, true));
}

#[test]
fn the_facet_with_the_largest_ball_is_refined_first() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut delaunay = Delaunay::try_from(coordinates(&random_ball())).unwrap();
    let largest = delaunay
        .surface_facets(&ball)
        .into_iter()
        .max_by(|a, b| a.radius.value().total_cmp(&b.radius.value()))
        .unwrap();
    let before = delaunay.points.len();
    delaunay.refine_surface(&ball, &criteria(0.0, 0.0, f64::INFINITY, 1));
    assert_eq!(delaunay.points.len(), before + 1);
    assert_eq!(
        position(&delaunay, before),
        from_fn(|axis| largest.center[axis].value())
    );
}

fn vertices(points: [[f64; 3]; 4]) -> Vec<Coordinate<3>> {
    points.map(|point| point.into()).to_vec()
}

#[test]
fn the_circumcenter_of_a_regular_tetrahedron_is_found_and_that_of_a_flat_one_is_not() {
    let regular = vertices([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.75f64.sqrt(), 0.0],
        [0.5, 0.75f64.sqrt() / 3.0, (2.0f64 / 3.0).sqrt()],
    ]);
    let center = circumcenter_of(&regular).unwrap();
    let radius = (&center - &regular[0]).norm();
    regular
        .iter()
        .for_each(|vertex| assert!(((&center - vertex).norm() - radius).abs() < 1e-12 * radius));
    let flat = vertices([
        [
            0.7871442542763134,
            -1.0495256723684179,
            -0.15878906423444766,
        ],
        [
            0.6944271910538818,
            -0.8472135953920257,
            2.2338418895580565e-17,
        ],
        [
            0.6944271910755858,
            -0.8472135953486177,
            3.072220515415446e-17,
        ],
        [
            0.6944271910437904,
            -0.8472135954122083,
            -7.500762702915255e-17,
        ],
    ]);
    assert!(circumcenter_of(&flat).is_none());
}

#[test]
fn a_ball_is_not_found_where_the_surface_is_not_between_the_circumcenters() {
    let torus = torus();
    let points = even_torus(1.0, 0.35, 0.1);
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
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
}

struct Counting<'a, S> {
    solid: &'a S,
    asked: Cell<usize>,
}

impl<S: SolidOracle> SolidOracle for Counting<'_, S> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.solid.signed_distance(point)
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.asked.set(self.asked.get() + 1);
        self.solid.inside(point)
    }
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        self.solid.project(point)
    }
}

/// The facets are those expected, with their balls equal to within the relative tolerance, which
/// is none for the same.
fn the_same(found: &[SurfaceFacet], expected: &[SurfaceFacet], tolerance: f64) {
    assert_eq!(found.len(), expected.len());
    found.iter().zip(expected).for_each(|(a, b)| {
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.tetrahedra, b.tetrahedra);
        let limit = tolerance * b.radius.value();
        assert!((&a.center - &b.center).norm().value() <= limit);
        assert!((a.radius - b.radius).abs().value() <= limit);
        assert!((a.offset - b.offset).abs().value() <= limit);
    })
}

#[test]
fn what_is_found_of_the_facets_is_not_asked_of_the_solid_again() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let delaunay = Delaunay::try_from(coordinates(&random_ball())).unwrap();
    let counting = Counting {
        solid: &ball,
        asked: Cell::new(0),
    };
    let mut found = Found::default();
    let first = delaunay.facets(&counting, &mut found);
    let asked = counting.asked.get();
    assert!(first.len() > 20 && asked > 1000, "{} {asked}", first.len());
    the_same(&delaunay.facets(&counting, &mut found), &first, 0.0);
    assert_eq!(counting.asked.get(), asked);
}

#[test]
fn what_is_kept_is_what_is_found_again_after_points_are_added_whether_or_not_it_is_forgotten() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut points = fibonacci(150);
    points.extend(cube());
    [false, true].into_iter().for_each(|forget| {
        let mut delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
        let mut found = Found::default();
        let settings = criteria(25.0, 0.02, 0.01, 100);
        let bad: Vec<SurfaceFacet> = delaunay
            .facets(&ball, &mut found)
            .into_iter()
            .filter(|facet| delaunay.is_bad(facet, &settings))
            .collect();
        let mut destroyed = FxHashSet::default();
        let added = delaunay.insert_centers(bad, 15, &mut destroyed, &mut 0);
        assert!(added > 3, "{added}");
        delaunay.put_finite_first();
        if forget {
            found.forget(&destroyed);
        }
        let counting = Counting {
            solid: &ball,
            asked: Cell::new(0),
        };
        let kept = delaunay.facets(&counting, &mut found);
        let asked = counting.asked.get();
        let fresh = delaunay.facets(&ball, &mut Found::default());
        the_same(&kept, &fresh, 1e-9);
        let counting = Counting {
            solid: &ball,
            asked: Cell::new(0),
        };
        delaunay.facets(&counting, &mut Found::default());
        assert!(
            asked < counting.asked.get(),
            "{asked} {}",
            counting.asked.get()
        );
    });
}

#[test]
fn forgetting_a_tetrahedron_forgets_it_and_the_pairs_it_is_in_and_nothing_else() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let delaunay = Delaunay::try_from(coordinates(&random_ball())).unwrap();
    let mut found = Found::default();
    let facets = delaunay.facets(&ball, &mut found);
    let tetrahedron = facets[0].tetrahedra[0];
    let (sides, balls) = (found.sides.len(), found.balls.len());
    let pairs = found
        .balls
        .keys()
        .filter(|pair| pair.contains(&tetrahedron))
        .count();
    assert!(found.sides.contains_key(&tetrahedron) && pairs > 0 && pairs < balls);
    found.forget(&FxHashSet::from_iter([tetrahedron]));
    assert!(!found.sides.contains_key(&tetrahedron));
    assert_eq!(
        (found.sides.len(), found.balls.len()),
        (sides - 1, balls - pairs)
    );
    assert!(found.balls.keys().all(|pair| !pair.contains(&tetrahedron)));
}
