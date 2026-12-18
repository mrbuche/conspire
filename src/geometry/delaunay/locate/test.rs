use super::super::{
    Delaunay, Predicates,
    test::{CELLS, check, coordinates, determinant, lattice},
};
use crate::geometry::predicates::test::Lcg;
use crate::math::assert::AssertionError;
use core::{array::from_fn, cmp::Ordering};

fn walking<const D: usize>() -> Result<(), AssertionError>
where
    Delaunay<D>: Predicates<D>,
{
    let (lattice, mut nodes) = lattice::<D>();
    let points = coordinates(
        &lattice
            .iter()
            .map(|point| point.map(|x| x as f64))
            .collect::<Vec<_>>(),
    );
    nodes.chunks_exact_mut(D + 1).for_each(|simplex| {
        if Delaunay::<D>::orient(|slot| &points[simplex[slot]]) == Ordering::Less {
            simplex.swap(1, 2)
        }
    });
    let delaunay = Delaunay::from_simplices(points, nodes);
    check(&delaunay)?;
    let quarters: Vec<[i64; D]> = lattice.iter().map(|point| point.map(|x| 4 * x)).collect();
    let mut random = Lcg(7);
    let mut inside = 0;
    (0..4000).for_each(|_| {
        let query: [i64; D] = from_fn(|_| (random.bits() % (6 * CELLS as u64 + 1)) as i64 - 4);
        let point = query.map(|x| x as f64 / 4.0).into();
        let start = (random.bits() % delaunay.len() as u64) as usize;
        let found = delaunay.walk(&point, start);
        let side = |slot: usize| {
            let corners: Vec<[i64; D]> = delaunay
                .nodes(found)
                .iter()
                .enumerate()
                .map(
                    |(other, &node)| {
                        if other == slot { query } else { quarters[node] }
                    },
                )
                .collect();
            determinant(&corners)
        };
        match delaunay.infinite(found) {
            None => {
                inside += 1;
                (0..=D).for_each(|slot| assert!(side(slot) >= 0))
            }
            Some(slot) => assert!(side(slot) > 0),
        }
        assert_eq!(
            delaunay.infinite(found).is_none(),
            query.iter().all(|x| (0..=4 * CELLS).contains(x))
        )
    });
    assert!(inside > 500);
    Ok(())
}

#[test]
fn walking_finds_the_triangle_holding_a_point_or_the_hull_edge_it_is_beyond()
-> Result<(), AssertionError> {
    walking::<2>()?;
    Ok(())
}

#[test]
fn walking_finds_the_tetrahedron_holding_a_point_or_the_hull_face_it_is_beyond()
-> Result<(), AssertionError> {
    walking::<3>()?;
    Ok(())
}
