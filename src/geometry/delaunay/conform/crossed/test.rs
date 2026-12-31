use super::{
    super::{
        super::{Delaunay, Predicates},
        Boundary, Constraints,
        test::{delaunay, schonhardt, stacked, surface, tetrahedron, torus},
    },
    Crossed,
};
use crate::geometry::mesh::{
    Watertight,
    test::{cuboid, watertight},
};
use crate::math::assert::AssertionError;
use alloc::collections::BTreeSet;
use core::cmp::Ordering;

fn searched(delaunay: &Delaunay<3>, triangles: &[[usize; 3]]) -> BTreeSet<usize> {
    let points = delaunay.points();
    let orientation =
        |nodes: [usize; 4]| delaunay.orient_nodes(|slot| (nodes[slot], &points[nodes[slot]]));
    let [a, b, c] = triangles[0];
    (0..delaunay.number_of_elements())
        .filter(|&element| {
            let nodes = delaunay.element(element);
            nodes.iter().any(|&u| {
                orientation([a, b, c, u]) == Ordering::Greater
                    && nodes.iter().any(|&v| {
                        orientation([a, b, c, v]) == Ordering::Less
                            && triangles.iter().any(|&[x, y, z]| {
                                let turns = [[x, y], [y, z], [z, x]]
                                    .map(|[from, to]| orientation([u, v, from, to]));
                                !(turns.contains(&Ordering::Less)
                                    && turns.contains(&Ordering::Greater))
                            })
                    })
            })
        })
        .collect()
}

fn check(delaunay: &Delaunay<3>, solid: &Watertight) -> Vec<Crossed> {
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let splits = delaunay.grouped_splits();
    let absent = delaunay.absent(&constraints);
    assert!(absent.pieces.is_empty());
    let crossed = delaunay.crossed(delaunay.absent(&constraints));
    constraints
        .facets
        .iter()
        .enumerate()
        .for_each(|(index, facet)| {
            let parts: Vec<&Crossed> = crossed.iter().filter(|part| part.facet == index).collect();
            let mut triangles: Vec<[usize; 3]> = parts
                .iter()
                .flat_map(|part| part.triangles.iter().copied())
                .collect();
            triangles.sort_unstable();
            assert_eq!(triangles, absent.facets[index]);
            let elements: Vec<usize> = parts
                .iter()
                .flat_map(|part| part.elements.iter().copied())
                .collect();
            let distinct: BTreeSet<usize> = elements.iter().copied().collect();
            assert_eq!(distinct.len(), elements.len());
            assert!(parts.iter().all(|part| !part.elements.is_empty()));
            assert_eq!(
                distinct,
                searched(delaunay, &delaunay.facet_triangles(facet, &splits)),
                "facet {index}"
            );
        });
    crossed
}

#[test]
fn a_point_by_a_face_has_tetrahedra_that_pass_through_it() -> Result<(), AssertionError> {
    let solid = tetrahedron();
    let mut delaunay = delaunay(&solid)?;
    assert!(check(&delaunay, &solid).is_empty());
    delaunay.insert([1.0 / 3.0, 1.0 / 3.0, -0.01].into())?;
    let crossed = check(&delaunay, &solid);
    assert_eq!(crossed.len(), 1);
    assert_eq!(crossed[0].triangles, [[0, 1, 2]]);
    Ok(())
}

#[test]
fn a_facet_that_is_passed_through_in_two_places_has_two_parts() -> Result<(), AssertionError> {
    let side = 5;
    let node = |i: usize, j: usize| i * side + j;
    let apex = side * side;
    let mut points: Vec<[f64; 3]> = (0..side)
        .flat_map(|i| (0..side).map(move |j| [i as f64, j as f64, 0.0]))
        .collect();
    points.push([2.0, 2.0, 6.0]);
    let mut faces = Vec::new();
    (0..side - 1).for_each(|i| {
        (0..side - 1).for_each(|j| {
            faces.push([node(i, j), node(i + 1, j + 1), node(i + 1, j)]);
            faces.push([node(i, j), node(i, j + 1), node(i + 1, j + 1)]);
        });
        let last = side - 1;
        faces.push([node(i, 0), node(i + 1, 0), apex]);
        faces.push([node(i + 1, last), node(i, last), apex]);
        faces.push([node(0, i + 1), node(0, i), apex]);
        faces.push([node(last, i), node(last, i + 1), apex]);
    });
    let solid = surface(&points, &faces);
    let mut delaunay = delaunay(&solid)?;
    for point in [[0.6, 0.4, -0.05], [3.4, 3.6, -0.05]].into_iter() {
        delaunay.insert(point.into())?;
    }

    let crossed = check(&delaunay, &solid);
    assert_eq!(crossed.len(), 2);
    assert_eq!(crossed[0].facet, crossed[1].facet);
    Ok(())
}

#[test]
fn points_by_the_faces_of_a_box_have_tetrahedra_that_pass_through_them()
-> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0]));
    let mut delaunay = delaunay(&solid)?;
    for point in [[0.5, 1.0, -0.01], [1.01, 0.5, 1.5], [0.3, 0.7, 2.99]].into_iter() {
        delaunay.insert(point.into())?;
    }

    assert!(!check(&delaunay, &solid).is_empty());
    Ok(())
}

#[test]
fn surfaces_whose_segments_are_split_have_what_passes_through_their_facets()
-> Result<(), AssertionError> {
    let mut found = 0;
    for solid in [schonhardt(), torus(7, 4), stacked(0)?, stacked(1)?] {
        let mut delaunay = delaunay(&solid)?;
        delaunay.conform(&solid, Boundary::Exact, 10_000)?;
        found += check(&delaunay, &solid).len();
    }
    assert!(found > 0);
    Ok(())
}

#[test]
fn a_facet_with_a_segment_missing_is_left_out() -> Result<(), AssertionError> {
    let solid = schonhardt();
    let delaunay = delaunay(&solid)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let absent = delaunay.absent(&constraints);
    assert!(!absent.pieces.is_empty());
    assert!(
        delaunay
            .crossed(delaunay.absent(&constraints))
            .iter()
            .all(|part| {
                part.triangles.iter().all(|&[a, b, c]| {
                    [[a, b], [a, c], [b, c]]
                        .iter()
                        .all(|edge| !absent.pieces.contains(edge))
                })
            })
    );
    Ok(())
}

#[test]
fn triangles_on_the_two_sides_of_an_edge_are_passed_through_apart() -> Result<(), AssertionError> {
    let solid = surface(
        &[
            [0.0, 0.0, 0.0],
            [1.0, -5.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 5.0, 0.0],
            [1.0, 0.0, 8.0],
        ],
        &[
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
    );
    let mut delaunay = delaunay(&solid)?;
    for point in [[1.0, -3.0, -0.1], [1.0, 3.0, -0.1]].into_iter() {
        delaunay.insert(point.into())?;
    }

    assert!(
        (0..delaunay.number_of_elements()).any(|element| {
            let element = delaunay.element(element);
            element.contains(&0) && element.contains(&2)
        }),
        "the diagonal is not an edge"
    );
    let crossed = check(&delaunay, &solid);
    let triangles: Vec<_> = crossed.iter().map(|part| part.triangles.clone()).collect();
    assert_eq!(triangles, [vec![[0, 1, 2]], vec![[0, 2, 3]]]);
    Ok(())
}
