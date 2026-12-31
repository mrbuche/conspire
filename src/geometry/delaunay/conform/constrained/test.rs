use super::super::{
    super::{Delaunay, face, test::check},
    Boundary, Constraints,
    test::{bent, delaunay, schonhardt, slit, torus, unused_nodes},
};
use crate::{
    geometry::{
        Coordinate,
        mesh::{Watertight, test::solid},
        predicates::test::Lcg,
    },
    hash::FxHashSet,
    math::{CrossProduct, Tensor, TensorVec, assert::AssertionError},
};
use core::cmp::Ordering;

fn prepared(solid: &Watertight) -> Result<(Delaunay<3>, FxHashSet<[usize; 3]>), AssertionError> {
    let mut delaunay = delaunay(solid)?;
    delaunay.conform(solid, Boundary::Exact, 20_000)?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    delaunay.recover(&constraints)?;
    let walls = delaunay.walls(&constraints);
    Ok((delaunay, walls))
}

fn solids() -> Vec<Watertight> {
    vec![
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        solid([0.0; 3], [1.0, 2.0, 3.0]),
    ]
}

fn inside_volume(delaunay: &Delaunay<3>, walls: &FxHashSet<[usize; 3]>) -> (f64, bool) {
    let inside = delaunay.enclosed(&delaunay.marks(walls));
    let mut total = 0.0;
    for element in (0..delaunay.elements).filter(|&element| inside[element]) {
        let [a, b, c, d] = delaunay
            .element(element)
            .map(|node| &delaunay.points()[node]);
        total += ((b - a).cross(&(c - a)) * (d - a)).value() / 6.0;
    }
    let turns: Vec<Ordering> = (0..delaunay.elements)
        .map(|element| {
            let nodes = delaunay.nodes(element);
            delaunay.orientation(element, 0, nodes[0], &delaunay.points()[nodes[0]])
        })
        .collect();
    let same = turns[0] != Ordering::Equal && turns.iter().all(|&turn| turn == turns[0]);
    (total, same)
}

fn within(delaunay: &Delaunay<3>, element: usize, random: Option<&mut Lcg>) -> Coordinate<3> {
    let corners = delaunay.vertices(element);
    let weights: Vec<f64> = match random {
        Some(random) => (0..4).map(|_| random.unit().powi(3) + 1e-3).collect(),
        None => vec![1.0; 4],
    };
    let total: f64 = weights.iter().sum();
    let sum = corners[1..]
        .iter()
        .zip(&weights[1..])
        .fold(corners[0] * weights[0], |sum, (&corner, &weight)| {
            &sum + &(corner * weight)
        });
    &sum * (1.0 / total)
}

#[test]
fn points_are_added_within_the_space_without_a_wall_being_crossed() -> Result<(), AssertionError> {
    let (mut accepted, mut at_a_wall, mut stopped) = (0, 0, 0);
    for solid in solids() {
        let (mut delaunay, walls) = prepared(&solid)?;
        let (before, same) = inside_volume(&delaunay, &walls);
        assert!(same);
        assert_eq!(unused_nodes(&delaunay), 0);
        let mut random = Lcg(7);
        for step in 0..400 {
            delaunay.put_finite_first();
            let marks = delaunay.marks(&walls);
            let inside = delaunay.enclosed(&marks);
            let touching = step % 2 == 0;
            let candidates: Vec<usize> = (0..delaunay.elements)
                .filter(|&element| inside[element] && (!touching || marks[element].contains(&true)))
                .collect();
            if candidates.is_empty() {
                continue;
            }
            let seed = candidates[random.bits() as usize % candidates.len()];
            let point = if step % 4 < 2 {
                within(&delaunay, seed, None)
            } else {
                within(&delaunay, seed, Some(&mut random))
            };
            let node = delaunay.points().len();
            if let Some(cavity) = delaunay.cavity_within(seed, node, &point, &walls) {
                assert!(cavity.simplices.contains(&seed));
                assert!(cavity.simplices.iter().all(|&simplex| inside[simplex]));
                stopped += usize::from(cavity.simplices.iter().any(|&simplex| {
                    (0..4).any(|slot| {
                        let neighbor = delaunay.neighbors(simplex)[slot];
                        marks[simplex][slot] && delaunay.conflicts(neighbor, node, &point)
                    })
                }));
                delaunay.points.push(point);
                delaunay.fill(cavity);
                accepted += 1;
                at_a_wall += usize::from(touching);
            }
            if step % 20 == 0 {
                delaunay.put_finite_first();
                check(&delaunay)?;
                assert_eq!(unused_nodes(&delaunay), 0, "step {step}");
            }
        }
        delaunay.put_finite_first();
        check(&delaunay)?;
        let (after, same) = inside_volume(&delaunay, &walls);
        assert!((after - before).abs() < 1e-9 * before, "{after} {before}");
        assert!(same);
        let faces: FxHashSet<[usize; 3]> = (0..delaunay.len())
            .flat_map(|element| (0..4).map(move |slot| (element, slot)))
            .filter(|&(element, _)| delaunay.alive(element))
            .map(|(element, slot)| face(delaunay.nodes(element), slot))
            .collect();
        assert!(walls.iter().all(|wall| faces.contains(wall)));
    }
    assert!(accepted > 100 && at_a_wall > 50, "{accepted} {at_a_wall}");
    assert!(stopped > 5, "{stopped}");
    Ok(())
}

#[test]
fn a_point_beyond_a_wall_is_not_added() -> Result<(), AssertionError> {
    let solid = solid([0.0; 3], [1.0, 2.0, 3.0]);
    let (delaunay, walls) = prepared(&solid)?;
    let marks = delaunay.marks(&walls);
    let inside = delaunay.enclosed(&marks);
    let mut tried = 0;
    for seed in (0..delaunay.elements).filter(|&element| inside[element]) {
        for slot in (0..4).filter(|&slot| marks[seed][slot]) {
            let nodes = delaunay.nodes(seed);
            let apex = delaunay.points()[nodes[slot]].clone();
            let on_wall: Vec<&Coordinate<3>> = (0..4)
                .filter(|&other| other != slot)
                .map(|other| &delaunay.points()[nodes[other]])
                .collect();
            let middle = &(&(on_wall[0] + on_wall[1]) + on_wall[2]) * (1.0 / 3.0);
            let beyond = &(&middle * 2.0) - &apex;
            let node = delaunay.points().len();
            assert!(
                delaunay
                    .cavity_within(seed, node, &beyond, &walls)
                    .is_none()
            );
            tried += 1;
        }
    }
    assert!(tried > 4);
    Ok(())
}

#[test]
fn a_point_is_not_added_where_a_wall_would_be_inside_what_it_replaces() -> Result<(), AssertionError>
{
    let mut got_around = 0;
    for solid in solids() {
        let (delaunay, _) = prepared(&solid)?;
        let node = delaunay.points().len();
        for element in 0..delaunay.elements {
            let point = within(&delaunay, element, None);
            let Some(open) = delaunay.cavity_within(element, node, &point, &FxHashSet::default())
            else {
                continue;
            };
            for (slot, other) in delaunay.neighbors(element).iter().enumerate() {
                if !open.simplices.contains(other) {
                    continue;
                }
                let walls = FxHashSet::from_iter([face(delaunay.nodes(element), slot)]);
                match delaunay.cavity_within(element, node, &point, &walls) {
                    Some(cavity) => assert!(!cavity.simplices.contains(other)),
                    None => got_around += 1,
                }
            }
        }
    }
    assert!(got_around > 0);
    Ok(())
}
