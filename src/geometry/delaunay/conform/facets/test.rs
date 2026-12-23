use super::{
    super::{
        super::{Delaunay, Predicates, Split},
        Boundary, Constraints,
        test::{bent, blunt, delaunay, empty_balls, schonhardt, surface, torus, turned},
    },
    Splits,
    mesh::{FacetMesh, sides},
};
use crate::math::assert::AssertionError;
use crate::units::Angle;
use crate::{
    geometry::{
        delaunay::{DelaunayError, test::check},
        mesh::{
            Watertight,
            test::{cuboid, watertight},
        },
        predicates::orient3d,
    },
    math::{CrossProduct, Tensor},
};
use alloc::collections::BTreeSet;
use core::cmp::Ordering;

fn pyramid() -> Watertight {
    surface(
        &[
            [0.0, 0.0, 0.0],
            [2.0, -0.5, 0.0],
            [4.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [2.0, 1.0, 1.0],
        ],
        &[
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
    )
}

fn sorted(mut triangle: [usize; 3]) -> [usize; 3] {
    triangle.sort_unstable();
    triangle
}

fn area(delaunay: &Delaunay<3>, triangles: &[[usize; 3]]) -> f64 {
    triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|node| &delaunay.points()[node]);
            (b - a).cross(c - a).norm().value() / 2.0
        })
        .sum()
}

fn triangulated(solid: &Watertight) -> Result<(Delaunay<3>, usize), AssertionError> {
    let mut delaunay = delaunay(solid)?;
    let report = delaunay.conform(solid, Boundary::Exact, 10_000)?;
    assert!(report.unrecovered.is_empty());
    let total = checked(&delaunay, solid)?;
    Ok((delaunay, total))
}

fn checked(delaunay: &Delaunay<3>, solid: &Watertight) -> Result<usize, AssertionError> {
    let splits: Splits = delaunay.grouped_splits();
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let mut pieces = BTreeSet::new();
    let mut outlines = BTreeSet::new();
    let mut total = 0;
    constraints.segments.iter().for_each(|&[a, b]| {
        let mut nodes = vec![a];
        nodes.extend(splits.get(&[a, b]).into_iter().flatten());
        nodes.push(b);
        nodes.windows(2).for_each(|ends| {
            pieces.insert([ends[0].min(ends[1]), ends[0].max(ends[1])]);
        })
    });
    for facet in constraints.facets.iter() {
        let triangles = delaunay.facet_triangles(facet, &splits);
        total += triangles.len();
        let whole = area(delaunay, &facet.triangles);
        assert!((area(delaunay, &triangles) - whole).abs() < 1e-12 * whole);
        let directed: BTreeSet<[usize; 2]> = triangles
            .iter()
            .flat_map(|&triangle| sides(triangle))
            .collect();
        assert_eq!(directed.len(), 3 * triangles.len());
        directed
            .iter()
            .filter(|&&[u, v]| !directed.contains(&[v, u]))
            .for_each(|&[u, v]| {
                outlines.insert([u.min(v), u.max(v)]);
            });
        let points = delaunay.points();
        let off = (0..points.len())
            .find(|&node| {
                delaunay.orient_nodes(|slot| {
                    let node = if slot == 3 { node } else { triangles[0][slot] };
                    (node, &points[node])
                }) != Ordering::Equal
            })
            .ok_or("every node is in the plane of the facet")?;
        for &triangle in triangles.iter() {
            let [a, b, c] = triangle;
            let side = delaunay.orient_nodes(|slot| {
                let node = [a, b, c, off][slot];
                (node, &points[node])
            });
            for &other in triangles.iter() {
                if other.iter().filter(|node| triangle.contains(node)).count() == 2 {
                    let &apex = other
                        .iter()
                        .find(|node| !triangle.contains(node))
                        .ok_or("a neighboring triangle has no apex")?;
                    assert_ne!(
                        delaunay.ball_nodes(|slot| {
                            let node = [a, b, c, off, apex][slot];
                            (node, &points[node])
                        }),
                        side,
                        "{apex} is in the circle of {triangle:?}"
                    )
                }
            }
        }
    }

    assert_eq!(outlines, pieces);
    Ok(total)
}

#[test]
fn a_diagonal_that_is_not_delaunay_is_flipped() -> Result<(), AssertionError> {
    let solid = pyramid();
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let base = constraints
        .facets
        .iter()
        .find(|facet| facet.triangles.len() == 2)
        .ok_or("the base is not one facet")?;
    let mut triangles: Vec<[usize; 3]> = delaunay(&solid)?
        .facet_triangles(base, &Splits::default())
        .into_iter()
        .map(sorted)
        .collect();
    triangles.sort_unstable();
    assert_eq!(triangles, [[0, 1, 3], [1, 2, 3]]);
    assert!(delaunay(&solid)?.conformity(&solid).is_conforming());
    Ok(())
}

#[test]
fn facets_are_triangulated_with_their_split_segments() -> Result<(), AssertionError> {
    for solid in [
        pyramid(),
        bent(),
        schonhardt(),
        torus(12, 6),
        watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0])),
    ] {
        triangulated(&solid)?;
        triangulated(&turned(&solid, Angle::radians(0.37)))?;
    }
    Ok(())
}

#[test]
fn a_split_segment_is_there_and_its_facets_are_told_by_their_triangles()
-> Result<(), AssertionError> {
    for solid in [
        schonhardt(),
        turned(&schonhardt(), Angle::radians(0.37)),
        torus(12, 6),
    ] {
        let (delaunay, total) = triangulated(&solid)?;
        let conformity = delaunay.conformity(&solid);
        assert!(conformity.segments.is_empty());
        let faces: BTreeSet<[usize; 3]> = (0..delaunay.number_of_elements())
            .flat_map(|element| {
                let [a, b, c, d] = delaunay.element(element);
                [[a, b, c], [a, b, d], [a, c, d], [b, c, d]].map(sorted)
            })
            .collect();
        let splits = delaunay.grouped_splits();
        let mut missing: Vec<[usize; 3]> =
            Constraints::of(solid.faces(), solid.mesh().coordinates())
                .facets
                .iter()
                .flat_map(|facet| delaunay.facet_triangles(facet, &splits))
                .map(sorted)
                .filter(|triangle| !faces.contains(triangle))
                .collect();
        let mut reported: Vec<[usize; 3]> = conformity.facets.iter().flatten().copied().collect();
        reported.sort_unstable();
        missing.sort_unstable();
        assert_eq!(reported, missing);
        assert!(reported.len() < total);
    }
    Ok(())
}

#[test]
fn facets_are_triangulated_with_the_points_placed_in_them() -> Result<(), AssertionError> {
    for solid in [
        turned(&bent(), Angle::radians(0.37)),
        watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0])),
    ] {
        let mut delaunay = delaunay(&solid)?;
        delaunay.conform(&solid, Boundary::Exact, 10_000)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        let segments: BTreeSet<[usize; 2]> = constraints.segments.iter().copied().collect();
        let before = checked(&delaunay, &solid)?;
        let (mut inside, mut on) = (0, 0);
        for &corners in constraints.facets.iter().flat_map(|facet| &facet.triangles) {
            let [a, b, c] = corners;
            let edges = [
                ([a, b], [0.5, 0.0]),
                ([a, c], [0.0, 0.5]),
                ([b, c], [0.5, 0.5]),
            ];
            let interior = edges
                .into_iter()
                .filter(|&([u, v], _)| !segments.contains(&[u.min(v), u.max(v)]))
                .map(|(_, weights)| (weights, true));
            let weights = [[0.25, 0.25], [0.125, 0.625], [0.5, 0.125]];
            for (weights, edge) in interior.chain(weights.map(|weights| (weights, false))) {
                if let Ok((_, cavity)) = delaunay.place(Split::Facet { corners, weights }, 0) {
                    delaunay.fill(cavity);
                    delaunay.put_finite_first();
                    if edge { on += 1 } else { inside += 1 }
                }
            }
        }
        assert!(inside > 0 && on > 0, "{inside} {on}");
        assert_eq!(checked(&delaunay, &solid)?, before + 2 * (inside + on));
        let splits = delaunay.grouped_splits();
        let used: BTreeSet<usize> = constraints
            .facets
            .iter()
            .flat_map(|facet| delaunay.facet_triangles(facet, &splits))
            .flatten()
            .collect();
        assert!(
            splits
                .triangles
                .values()
                .flatten()
                .all(|node| used.contains(node))
        );
    }
    Ok(())
}

#[test]
fn a_point_on_an_edge_splits_the_triangles_on_both_sides_of_it() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0]));
    let mut delaunay = delaunay(&solid)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let facet = &constraints.facets[0];
    let [a, b, c] = facet.triangles[0];
    let (corners, weights) = [
        ([a, b], [0.5, 0.0]),
        ([a, c], [0.0, 0.5]),
        ([b, c], [0.5, 0.5]),
    ]
    .into_iter()
    .find(|([u, v], _)| !constraints.segments.contains(&[*u.min(v), *u.max(v)]))
    .map(|(_, weights)| ([a, b, c], weights))
    .ok_or("the facet has no diagonal")?;
    let (node, cavity) = delaunay.place(Split::Facet { corners, weights }, 0)?;
    delaunay.fill(cavity);
    delaunay.put_finite_first();
    let mut mesh = FacetMesh::new(&delaunay, facet, &Splits::default());
    mesh.insert(&delaunay, node, facet.triangles[0]);
    assert_eq!(mesh.triangles().len(), 4);
    assert!(
        mesh.triangles()
            .iter()
            .all(|&triangle| area(&delaunay, &[triangle]) > 0.1)
    );
    Ok(())
}

fn frame() -> Watertight {
    let ring = [[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]
        .into_iter()
        .chain([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]);
    let points: Vec<[f64; 3]> = [0.0, 1.0]
        .into_iter()
        .flat_map(|z| ring.clone().map(move |[x, y]| [x, y, z]))
        .collect();
    let faces: Vec<[usize; 3]> = (0..4)
        .flat_map(|k| {
            let n = (k + 1) % 4;
            let (inner, next) = (k + 4, n + 4);
            [
                [k + 8, n + 8, next + 8],
                [k + 8, next + 8, inner + 8],
                [k, next, n],
                [k, inner, next],
                [k, n, n + 8],
                [k, n + 8, k + 8],
                [inner, next + 8, next],
                [inner, inner + 8, next + 8],
            ]
        })
        .collect();
    surface(&points, &faces)
}

#[test]
fn a_point_is_found_from_a_triangle_across_a_hole_in_its_facet() -> Result<(), AssertionError> {
    let solid = frame();
    let mut delaunay = delaunay(&solid)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let facet = constraints
        .facets
        .iter()
        .find(|facet| facet.triangles.len() == 8)
        .ok_or("no facet has a hole")?;
    let nodes: Vec<usize> = facet
        .triangles
        .iter()
        .map(|&corners| {
            let split = Split::Facet {
                corners,
                weights: [0.3, 0.3],
            };
            let (node, cavity) = delaunay.place(split, 0)?;
            delaunay.fill(cavity);
            delaunay.put_finite_first();
            Ok(node)
        })
        .collect::<Result<_, DelaunayError>>()?;
    let empty = Splits::default();
    let triangles = FacetMesh::new(&delaunay, facet, &empty)
        .triangles()
        .to_vec();
    for &near in &triangles {
        for &node in &nodes {
            let mut mesh = FacetMesh::new(&delaunay, facet, &empty);
            mesh.insert(&delaunay, node, near);
            assert_eq!(mesh.triangles().len(), triangles.len() + 2);
        }
    }
    Ok(())
}

fn turned_to_start_least(mut triangle: [usize; 3]) -> [usize; 3] {
    let least = (0..3)
        .min_by_key(|&slot| triangle[slot])
        .unwrap_or_default();
    triangle.rotate_left(least);
    triangle
}

fn sorted_turns(triangles: &[[usize; 3]]) -> Vec<[usize; 3]> {
    let mut triangles: Vec<[usize; 3]> = triangles
        .iter()
        .map(|&triangle| turned_to_start_least(triangle))
        .collect();
    triangles.sort_unstable();
    triangles
}

#[test]
fn points_added_one_at_a_time_give_the_triangles_made_at_once() -> Result<(), AssertionError> {
    for solid in [
        turned(&bent(), Angle::radians(0.37)),
        watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0])),
    ] {
        let mut delaunay = delaunay(&solid)?;
        delaunay.conform(&solid, Boundary::Exact, 10_000)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        let splits = delaunay.grouped_splits();
        let mut meshes: Vec<FacetMesh> = constraints
            .facets
            .iter()
            .map(|facet| FacetMesh::new(&delaunay, facet, &splits))
            .collect();
        let weights = [[0.25, 0.25], [0.125, 0.625], [0.5, 0.125], [0.3, 0.3]];
        let (mut inside, mut outline) = (0, 0);
        for round in 0..weights.len() {
            for (index, facet) in constraints.facets.iter().enumerate() {
                let corners = facet.triangles[round % facet.triangles.len()];
                let split = Split::Facet {
                    corners,
                    weights: weights[round],
                };
                if let Ok((node, cavity)) = delaunay.place(split, 0) {
                    delaunay.fill(cavity);
                    delaunay.put_finite_first();
                    meshes[index].insert(&delaunay, node, corners);
                    inside += 1;
                }
            }
            for &segment in &constraints.segments {
                let nodes = delaunay.grouped_splits();
                let end = nodes
                    .get(&segment)
                    .and_then(|points| points.first().copied())
                    .unwrap_or(segment[1]);
                let split = Split::Segment {
                    ends: segment,
                    fraction: 0.5_f64.powi(round as i32 + 3),
                };
                if let Ok((node, cavity)) = delaunay.place(split, 0) {
                    delaunay.fill(cavity);
                    delaunay.put_finite_first();
                    meshes
                        .iter_mut()
                        .for_each(|mesh| mesh.split_edge(&delaunay, [segment[0], end], node));
                    outline += 1;
                }
            }
            let splits = delaunay.grouped_splits();
            for (mesh, facet) in meshes.iter().zip(&constraints.facets) {
                assert_eq!(
                    sorted_turns(mesh.triangles()),
                    sorted_turns(&delaunay.facet_triangles(facet, &splits))
                );
            }
        }
        assert!(inside > 0 && outline > 0, "{inside} {outline}");
        checked(&delaunay, &solid)?;
    }
    Ok(())
}

fn facet_points(
    solid: &Watertight,
    delaunay: &mut Delaunay<3>,
    weights: &[[f64; 2]],
) -> Vec<(usize, [usize; 3])> {
    let constraints = Constraints::of(
        &solid
            .mesh()
            .iter()
            .flat_map(|block| block.iter())
            .map(|face| [face[0], face[1], face[2]])
            .collect::<Vec<_>>(),
        solid.mesh().coordinates(),
    );
    let mut added = Vec::new();
    for &corners in constraints.facets.iter().flat_map(|facet| &facet.triangles) {
        for &weights in weights {
            if let Ok((node, cavity)) = delaunay.place(Split::Facet { corners, weights }, 0) {
                delaunay.fill(cavity);
                delaunay.put_finite_first();
                added.push((node, corners));
            }
        }
    }
    added
}

#[test]
fn points_placed_in_facets_are_exactly_in_their_planes() -> Result<(), AssertionError> {
    let solid = turned(&blunt(), Angle::radians(0.37));
    let mut delaunay = delaunay(&solid)?;
    delaunay.conform(&solid, Boundary::Exact, 10_000)?;
    let segments = delaunay.grouped_splits().segments;
    let added = facet_points(
        &solid,
        &mut delaunay,
        &[[0.3, 0.3], [0.1, 0.7], [0.45, 0.05]],
    );
    assert!(!added.is_empty());
    let points = delaunay.points();
    let mut off = 0;
    added.iter().for_each(|&(node, [a, b, c])| {
        assert_eq!(
            delaunay.orient_nodes(|slot| {
                let node = [a, b, c, node][slot];
                (node, &points[node])
            }),
            Ordering::Equal
        );
        off += usize::from(
            orient3d(&points[a], &points[b], &points[c], &points[node]) != Ordering::Equal,
        );
    });
    assert!(off > 0);
    assert_eq!(delaunay.grouped_splits().segments, segments);
    check(&delaunay)?;
    empty_balls(&delaunay)?;
    Ok(())
}

#[test]
fn a_point_of_a_facet_that_is_where_a_node_is_is_not_placed() -> Result<(), AssertionError> {
    let solid = turned(&blunt(), Angle::radians(0.37));
    let mut delaunay = delaunay(&solid)?;
    let corners = [0, 1, 4];
    let mut differed = 0;
    for steps in 1..32 {
        let fraction = steps as f64 / 32.0;
        let (node, cavity) = delaunay.place(
            Split::Segment {
                ends: [1, 4],
                fraction,
            },
            0,
        )?;
        delaunay.fill(cavity);
        delaunay.put_finite_first();
        let nodes = delaunay.points().len();
        let within = Split::Facet {
            corners,
            weights: [1.0 - fraction, fraction],
        };
        let error = delaunay.place(within, 0).err();
        assert_eq!(error, Some(DelaunayError::Duplicate([node, nodes])));
        assert_eq!(delaunay.points().len(), nodes);
        assert_eq!(delaunay.splits.len(), nodes);
        let points = delaunay.points();
        let [a, b, c] = corners.map(|corner| &points[corner]);
        let rounded = &(a + &(b - a) * (1.0 - fraction)) + &((c - a) * fraction);
        differed += usize::from((0..3).any(|axis| rounded[axis] != points[node][axis]));
    }
    assert!(differed > 0);
    check(&delaunay)?;
    Ok(())
}
