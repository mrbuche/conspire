use super::Found;
use crate::{
    geometry::{
        csg::Sphere,
        delaunay::{
            Delaunay, SurfaceFacet,
            carve::test::fibonacci,
            surface::test::{Counting, criteria, cube, random_ball, the_same},
            test::coordinates,
        },
    },
    hash::FxHashSet,
    units::Length,
};
use core::cell::Cell;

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
