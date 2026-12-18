use super::{circumcenter_of, circumsphere, radius_edge_ratio};
use crate::{
    geometry::{
        Coordinate,
        delaunay::{Delaunay, test::coordinates},
        predicates::test::Lcg,
    },
    math::{
        Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};
use core::{array::from_fn, ptr::eq};

fn points<const D: usize>(array: &[[f64; D]]) -> Vec<Coordinate<D>> {
    array.iter().map(|&point| point.into()).collect()
}

fn refs<const D: usize>(points: &[Coordinate<D>]) -> Vec<&Coordinate<D>> {
    points.iter().collect()
}

#[test]
fn a_right_triangle_has_its_center_on_the_hypotenuse() -> Result<(), AssertionError> {
    let (center, radius) = circumsphere(&refs(&points(&[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])));
    Assert::default().eq_within_tols(center, &Coordinate::const_from([1.0, 1.0]))?;
    Assert::default().eq_within_tols(radius, &Length::meters(2f64.sqrt()))
}

#[test]
fn a_tetrahedron_with_corners_of_a_cube_has_its_center_in_the_middle() -> Result<(), AssertionError>
{
    let corners = points(&[
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ]);
    let (center, radius) = circumsphere(&refs(&corners));
    Assert::default().eq_within_tols(center, &Coordinate::const_from([0.5; 3]))?;
    Assert::default().eq_within_tols(radius, &Length::meters(3f64.sqrt() / 2.0))?;
    Assert::default().eq_within_tols(radius_edge_ratio(&refs(&corners)), &(6f64.sqrt() / 4.0))
}

#[test]
fn the_ratio_is_over_the_shortest_edge() -> Result<(), AssertionError> {
    let triangle = points(&[[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]);
    let (_, radius) = circumsphere(&refs(&triangle));
    Assert::default().eq_within_tols(radius, &Length::meters(2.5))?;
    Assert::default().eq_within_tols(radius_edge_ratio(&refs(&triangle)), &(2.5 / 3.0))
}

#[test]
fn a_regular_triangle_has_the_smallest_ratio_and_a_flat_one_a_large_one() {
    let regular = radius_edge_ratio(&refs(&points(&[
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, 3f64.sqrt() / 2.0],
    ])));
    assert!((regular - 1.0 / 3f64.sqrt()).abs() < 1e-14);
    let flat = radius_edge_ratio(&refs(&points(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1e-3]])));
    assert!(flat > 100.0 * regular);
    let sliver = radius_edge_ratio(&refs(&points(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 1e-3],
    ])));
    assert!(sliver > 100.0 * 6f64.sqrt() / 4.0)
}

#[test]
fn points_on_a_line_or_plane_have_no_finite_circumsphere() {
    let (_, radius) = circumsphere(&refs(&points(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])));
    assert!(!radius.value().is_finite());
    let (_, radius) = circumsphere(&refs(&points(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])));
    assert!(!radius.value().is_finite())
}

macro_rules! delaunay {
    ($name:ident, $dimension:literal, $count:literal) => {
        #[test]
        fn $name() -> Result<(), AssertionError> {
            let mut random = Lcg(11);
            let points: Vec<[f64; $dimension]> =
                (0..$count).map(|_| from_fn(|_| random.unit())).collect();
            let delaunay = Delaunay::try_from(coordinates(&points))?;
            let mut checked = 0;
            for element in 0..delaunay.number_of_elements() {
                let ratio = delaunay.radius_edge_ratio(element);
                if ratio > 10.0 {
                    continue;
                }
                checked += 1;
                let center: Coordinate<$dimension> = delaunay.circumcenter(element);
                let distance = |node: usize| (&delaunay.points()[node] - &center).norm();
                let nodes = delaunay.element(element);
                let radius = distance(nodes[0]);
                for &node in &nodes {
                    Assert::default().eq_within_tols(&distance(node), &radius)?;
                }
                assert!((0..points.len()).all(|node| distance(node) >= radius * (1.0 - 1e-9)));
            }
            assert!(checked > delaunay.number_of_elements() / 4);
            Ok(())
        }
    };
}

delaunay!(
    circumspheres_of_a_triangulation_hold_no_points_in_the_plane,
    2,
    400
);
delaunay!(
    circumspheres_of_a_triangulation_hold_no_points_in_space,
    3,
    400
);

#[test]
#[should_panic(expected = "there is no such element")]
fn an_element_that_is_not_there_has_no_center() {
    let delaunay = Delaunay::try_from(coordinates(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])).unwrap();
    delaunay.circumcenter(1);
}

#[test]
fn the_circumcenter_of_a_regular_tetrahedron_is_found_and_that_of_a_flat_one_is_not()
-> Result<(), AssertionError> {
    let regular = points(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.75f64.sqrt(), 0.0],
        [0.5, 0.75f64.sqrt() / 3.0, (2.0f64 / 3.0).sqrt()],
    ]);
    let center = circumcenter_of(&refs(&regular)).ok_or("the tetrahedron has no circumcenter")?;
    let radius = (&center - &regular[0]).norm();
    regular
        .iter()
        .for_each(|vertex| assert!(((&center - vertex).norm() - radius).abs() < 1e-12 * radius));
    let flat = points(&[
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
    assert!(circumcenter_of(&refs(&flat)).is_none());
    Ok(())
}

#[test]
fn the_corners_of_a_tetrahedron_are_its_vertices() -> Result<(), AssertionError> {
    let mut random = Lcg(23);
    let points: Vec<[f64; 3]> = (0..200).map(|_| from_fn(|_| random.unit())).collect();
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    assert!(delaunay.number_of_elements() > 100);
    (0..delaunay.number_of_elements()).for_each(|element| {
        let (corners, vertices) = (delaunay.corners(element), delaunay.vertices(element));
        assert_eq!(corners.len(), vertices.len());
        let nodes = delaunay.element(element);
        corners.iter().zip(&vertices).for_each(|(corner, vertex)| {
            assert!(eq(*corner, *vertex));
            assert!(
                nodes
                    .iter()
                    .any(|&node| delaunay.points()[node] == **corner)
            )
        })
    });
    Ok(())
}

#[test]
#[should_panic(expected = "there is no such element")]
fn a_tetrahedron_that_is_not_there_has_no_corners() {
    let delaunay = Delaunay::try_from(coordinates(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))
    .unwrap();
    delaunay.corners(1);
}
