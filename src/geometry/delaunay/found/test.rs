use super::Found;
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        csg::Sphere,
        delaunay::{
            Delaunay, SurfaceFacet,
            carve::test::fibonacci,
            surface::test::{Count, Counting, criteria, cube, random_ball, the_same},
            test::{coordinates, slots},
        },
    },
    math::{Tensor, TensorVec},
    units::Length,
};

#[test]
fn what_is_found_of_the_facets_is_not_asked_of_the_solid_again() -> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let delaunay = Delaunay::try_from(coordinates(&random_ball()))?;
    let counting = Counting {
        solid: &ball,
        asked: Count::new(0),
    };
    let mut found = Found::default();
    let first = delaunay.facets(&counting, &mut found);
    let asked = counting.asked.get();
    assert!(first.len() > 20 && asked > 1000, "{} {asked}", first.len());
    the_same(&delaunay.facets(&counting, &mut found), &first, 0.0);
    assert_eq!(counting.asked.get(), asked);
    Ok(())
}

#[test]
fn what_is_kept_is_what_is_found_again_after_points_are_added_without_making_the_slots_compact()
-> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut points = fibonacci(150);
    points.extend(cube());
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let mut found = Found::default();
    let settings = criteria(25.0, 0.02, 0.01, 100);
    let (mut added, mut freed) = (0, 0);
    for _ in 0..8 {
        let bad: Vec<SurfaceFacet> = delaunay
            .facets(&ball, &mut found)
            .into_iter()
            .filter(|facet| delaunay.is_bad(facet, &settings))
            .collect();
        added += delaunay.insert_centers(bad, 12, &mut 0);
        freed += delaunay.free.len();
        slots(&delaunay);
        let counting = Counting {
            solid: &ball,
            asked: Count::new(0),
        };
        let kept = delaunay.facets(&counting, &mut found);
        let asked = counting.asked.get();
        the_same(&kept, &delaunay.facets(&ball, &mut Found::default()), 1e-9);
        let counting = Counting {
            solid: &ball,
            asked: Count::new(0),
        };
        delaunay.facets(&counting, &mut Found::default());
        assert!(asked < counting.asked.get());
    }
    assert!(added > 40 && freed > 0, "{added} {freed}");
    Ok(())
}

#[test]
fn a_slot_made_into_another_simplex_is_not_taken_for_what_was_found_of_the_one_before()
-> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut delaunay = Delaunay::try_from(coordinates(&random_ball()))?;
    let mut found = Found::default();
    let before = delaunay.facets(&ball, &mut found);
    assert!(before.len() > 20);
    let kept: Vec<_> = (0..delaunay.len())
        .map(|slot| {
            delaunay
                .is_finite(slot)
                .then(|| delaunay.side(slot, &ball, &mut found))
                .flatten()
                .map(|(center, _)| center)
        })
        .collect();
    let node = delaunay.points.len();
    delaunay.points.push([0.0, 0.0, 0.1].into());
    let cavity = delaunay.cavity(node, 0)?;
    let held = cavity.simplices.clone();
    delaunay.fill(cavity);
    let reused: Vec<usize> = held
        .into_iter()
        .filter(|&slot| delaunay.is_finite(slot))
        .collect();
    let changed = reused
        .iter()
        .filter(|&&slot| {
            delaunay
                .side(slot, &ball, &mut found)
                .map(|(center, _)| center)
                != kept[slot]
        })
        .count();
    assert!(
        reused.len() > 3 && changed == reused.len(),
        "{} {changed}",
        reused.len()
    );
    Ok(())
}
