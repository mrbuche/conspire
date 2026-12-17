use super::super::{
    super::{DelaunayError, INFINITE, Predicates, test::check},
    Boundary, Constraints, Delaunay,
    test::{bent, delaunay, schonhardt, slit, tetrahedron, torus, turned},
};
use crate::{
    geometry::mesh::Watertight,
    math::{CrossProduct, Tensor, assert::AssertionError},
    units::Angle,
};
use core::{array::from_fn, cmp::Ordering};

fn volume(delaunay: &Delaunay<3>) -> f64 {
    (0..delaunay.number_of_elements())
        .map(|element| {
            let [a, b, c, d] = delaunay
                .element(element)
                .map(|node| &delaunay.points()[node]);
            let [u, v, w] = [b - a, c - a, d - a];
            u.cross(v) * w
        })
        .map(|product| product.value())
        .sum()
}

fn recovered(solid: &Watertight) -> Result<bool, AssertionError> {
    let mut delaunay = delaunay(solid)?;
    let report = delaunay.conform(solid, Boundary::Exact, 10_000)?;
    assert!(report.unrecovered.is_empty());
    let missing = !delaunay.conformity(solid).is_conforming();
    let before = volume(&delaunay);
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let protected = delaunay.recover(&constraints)?;
    check(&delaunay)?;
    assert!(delaunay.conformity(solid).is_conforming());
    assert!((volume(&delaunay) - before).abs() < 1e-9 * before);
    let used: Vec<bool> = (0..delaunay.points().len())
        .map(|node| delaunay.nodes.contains(&node))
        .collect();
    assert!(used.iter().all(|&used| used));
    assert_eq!(protected.len(), delaunay.len());
    let splits = delaunay.splits_by_segment();
    let triangles: usize = constraints
        .facets
        .iter()
        .map(|facet| delaunay.facet_triangles(facet, &splits).len())
        .sum();
    assert_eq!(
        protected.iter().flatten().filter(|&&marked| marked).count(),
        2 * triangles
    );
    for element in 0..delaunay.number_of_elements() {
        for slot in 0..4 {
            let neighbor = delaunay.neighbors(element)[slot];
            let back = delaunay
                .neighbors(neighbor)
                .iter()
                .position(|&other| other == element)
                .ok_or("a neighbor does not point back")?;
            assert_eq!(protected[element][slot], protected[neighbor][back]);
            let apex = delaunay.nodes(neighbor)[back];
            if !protected[element][slot] && apex != INFINITE {
                let own: [usize; 4] = from_fn(|slot| delaunay.nodes(element)[slot]);
                let nodes = [own[0], own[1], own[2], own[3], apex];
                assert_eq!(
                    delaunay.ball_nodes(|slot| (nodes[slot], &delaunay.points()[nodes[slot]])),
                    Ordering::Less,
                    "{apex} is in the sphere of {own:?}"
                )
            }
        }
    }
    let elements = delaunay.number_of_elements();
    assert_eq!(delaunay.recover(&constraints)?, protected);
    assert_eq!(delaunay.number_of_elements(), elements);
    Ok(missing)
}

#[test]
fn the_facets_of_a_surface_are_recovered() -> Result<(), AssertionError> {
    let mut missing = 0;
    for solid in [
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        turned(&slit(), Angle::radians(0.37)),
        turned(&bent(), Angle::radians(0.37)),
    ] {
        missing += usize::from(recovered(&solid)?);
    }
    assert!(missing > 1);
    Ok(())
}

#[test]
fn a_facet_with_a_point_in_it_that_is_not_of_the_surface_is_not_recovered()
-> Result<(), AssertionError> {
    let solid = tetrahedron();
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([0.25, 0.25, 0.0].into())?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    assert_eq!(
        delaunay.recover(&constraints),
        Err(DelaunayError::Unrecovered([0, 1, 2]))
    );
    check(&delaunay)?;
    Ok(())
}
