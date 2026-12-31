use super::{
    super::{
        super::{Delaunay, Predicates},
        Boundary, Constraints,
        crossed::Crossed,
        test::{delaunay, schonhardt, stacked, surface, tetrahedron, torus},
    },
    FACES, Shell,
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::mesh::{
        Watertight,
        test::{cuboid, watertight},
    },
    geometry::predicates::test::Lcg,
    hash::{FxHashMap, FxHashSet},
    math::CrossProduct,
};
use core::cmp::Ordering;

fn sorted(mut triangle: [usize; 3]) -> [usize; 3] {
    triangle.sort_unstable();
    triangle
}

fn enclosed(delaunay: &Delaunay<3>, faces: &[[usize; 3]]) -> f64 {
    let origin = &delaunay.points()[faces[0][0]];
    faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|node| &delaunay.points()[node] - origin);
            (a * b.cross(c)).value()
        })
        .sum()
}

fn closed(faces: &[[usize; 3]]) -> bool {
    let mut balance = FxHashMap::<[usize; 2], i32>::default();
    faces.iter().for_each(|&[a, b, c]| {
        [[a, b], [b, c], [c, a]].iter().for_each(|&[u, v]| {
            *balance.entry([u.min(v), u.max(v)]).or_default() += if u < v { 1 } else { -1 }
        })
    });
    balance.values().all(|&balance| balance == 0)
}

fn check(delaunay: &Delaunay<3>, part: &Crossed, shells: &[Shell; 2]) {
    let points = delaunay.points();
    let orientation =
        |nodes: [usize; 4]| delaunay.orient_nodes(|slot| (nodes[slot], &points[nodes[slot]]));
    let removed: f64 = part
        .elements
        .iter()
        .map(|&element| {
            let nodes = delaunay.nodes(element);
            enclosed(delaunay, &FACES.map(|face| face.map(|slot| nodes[slot])))
        })
        .sum();
    let [a, b, c] = part.triangles[0];
    let mut volumes = 0.0;
    shells
        .iter()
        .zip([Ordering::Less, Ordering::Greater])
        .for_each(|(shell, other)| {
            assert!(closed(&shell.faces));
            assert!(shell.is_closed());
            assert!(shell.nodes.is_sorted_by(|a, b| a < b));
            assert!(
                shell
                    .faces
                    .iter()
                    .flatten()
                    .all(|node| shell.nodes.binary_search(node).is_ok())
            );
            assert!(
                shell
                    .nodes
                    .iter()
                    .all(|&node| orientation([a, b, c, node]) != other)
            );
            let volume = enclosed(delaunay, &shell.faces);
            assert!(volume > 0.0);
            volumes += volume;
        });
    assert!(
        (volumes - removed).abs() < 1e-9 * removed,
        "{volumes} {removed}"
    );
    part.triangles.iter().for_each(|&triangle| {
        shells
            .iter()
            .for_each(|shell| assert!(shell.faces.iter().any(|&face| sorted(face) == triangle)))
    });
}

fn walls(delaunay: &Delaunay<3>, constraints: &Constraints) -> FxHashSet<[usize; 3]> {
    let splits = delaunay.grouped_splits();
    constraints
        .facets
        .iter()
        .flat_map(|facet| delaunay.facet_triangles(facet, &splits))
        .map(sorted)
        .collect()
}

fn parts(delaunay: &Delaunay<3>, solid: &Watertight) -> usize {
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let walls = walls(delaunay, &constraints);
    let crossed = delaunay.crossed(delaunay.absent(&constraints));
    crossed
        .iter()
        .for_each(|part| check(delaunay, part, &delaunay.shells(part, &walls)));
    crossed.len()
}

#[test]
fn each_face_of_a_tetrahedron_is_turned_toward_the_node_it_is_across_from()
-> Result<(), AssertionError> {
    let delaunay = delaunay(&tetrahedron())?;
    let nodes = delaunay.nodes(0);
    FACES.iter().enumerate().for_each(|(slot, face)| {
        let ordered = [face[0], face[1], face[2], slot].map(|slot| nodes[slot]);
        assert_eq!(
            delaunay.orient_nodes(|slot| (ordered[slot], &delaunay.points()[ordered[slot]])),
            Ordering::Greater
        )
    });
    Ok(())
}

#[test]
fn the_shells_on_the_two_sides_of_a_blocked_face_are_closed_and_fill_what_is_taken_out()
-> Result<(), AssertionError> {
    let solid = tetrahedron();
    let mut triangulation = delaunay(&solid)?;
    triangulation.insert([1.0 / 3.0, 1.0 / 3.0, -0.01].into())?;
    assert_eq!(parts(&triangulation, &solid), 1);
    let solid = watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0]));
    let mut triangulation = delaunay(&solid)?;
    for point in [[0.5, 1.0, -0.01], [1.01, 0.5, 1.5], [0.3, 0.7, 2.99]].into_iter() {
        triangulation.insert(point.into())?;
    }

    assert!(parts(&triangulation, &solid) > 0);
    Ok(())
}

#[test]
fn the_shells_of_surfaces_whose_segments_are_split_are_closed() -> Result<(), AssertionError> {
    let mut found = 0;
    for solid in [schonhardt(), torus(7, 4), stacked(0)?, stacked(1)?] {
        let mut triangulation = delaunay(&solid)?;
        triangulation.conform(&solid, Boundary::Exact, 10_000)?;
        found += parts(&triangulation, &solid);
    }
    assert!(found > 0);
    Ok(())
}

fn scattered(seed: u64) -> Result<(Watertight, Delaunay<3>), AssertionError> {
    let solid = surface(
        &[
            [0.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [2.0, 2.0, 6.0],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    );
    let mut triangulation = delaunay(&solid)?;
    let mut random = Lcg(seed);
    for _ in 0..40 {
        let point = [
            1.0 + 3.0 * random.unit(),
            1.0 + 3.0 * random.unit(),
            random.unit() - 0.5,
        ];
        triangulation.insert(point.into())?;
    }

    Ok((solid, triangulation))
}

#[test]
fn the_shells_of_a_face_blocked_in_many_places_are_closed() -> Result<(), AssertionError> {
    for seed in 1..6 {
        let (solid, triangulation) = scattered(seed)?;
        assert!(parts(&triangulation, &solid) > 0);
    }
    Ok(())
}

#[test]
fn a_wall_within_what_is_taken_out_is_in_its_shell_turned_both_ways() -> Result<(), AssertionError>
{
    let mut walled = 0;
    for seed in 1..4 {
        let (solid, triangulation) = scattered(seed)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        triangulation
            .crossed(triangulation.absent(&constraints))
            .iter()
            .for_each(|part| {
                let [a, b, c] = part.triangles[0];
                let points = triangulation.points();
                let on_one_side = |face: [usize; 3]| {
                    let sides = face.map(|node| {
                        triangulation.orient_nodes(|slot| {
                            let node = [a, b, c, node][slot];
                            (node, &points[node])
                        })
                    });
                    !(sides.contains(&Ordering::Less) && sides.contains(&Ordering::Greater))
                };
                let inner = part.elements.iter().find_map(|&element| {
                    (0..4).find_map(|slot| {
                        let neighbor = triangulation.neighbors(element)[slot];
                        let face = FACES[slot].map(|other| triangulation.nodes(element)[other]);
                        (part.elements.contains(&neighbor) && on_one_side(face)).then_some(face)
                    })
                });
                if let Some(inner) = inner {
                    let mut wall = FxHashSet::default();
                    wall.insert(sorted(inner));
                    let shells = triangulation.shells(part, &wall);
                    check(&triangulation, part, &shells);
                    let times: usize = shells
                        .iter()
                        .map(|shell| {
                            shell
                                .faces
                                .iter()
                                .filter(|&&face| sorted(face) == sorted(inner))
                                .count()
                        })
                        .sum();
                    assert_eq!(times, 2);
                    walled += 1;
                }
            });
    }
    assert!(walled > 0);
    Ok(())
}

#[test]
fn a_shell_is_closed_when_each_edge_is_turned_both_ways_and_not_when_a_face_is_missing() {
    let faces = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
    let shell = |faces: Vec<[usize; 3]>| Shell {
        faces,
        nodes: vec![0, 1, 2, 3],
    };
    assert!(shell(faces.clone()).is_closed());
    assert!(!shell(faces[1..].to_vec()).is_closed());
    assert!(!shell([faces.clone(), vec![faces[0]]].concat()).is_closed());
}
