use super::super::{
    Delaunay, DelaunayError, Predicates,
    test::{CELLS, check, coordinates, determinant, floats, lattice, slots},
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::predicates::test::Lcg,
    math::{Tensor, TensorVec},
};
use core::array::from_fn;

fn simplices<const D: usize>(delaunay: &Delaunay<D>) -> Vec<Vec<usize>>
where
    Delaunay<D>: Predicates<D>,
{
    let mut simplices: Vec<Vec<usize>> = (0..delaunay.len())
        .map(|simplex| {
            let mut nodes = delaunay.nodes(simplex).to_vec();
            nodes.sort_unstable();
            nodes
        })
        .collect();
    simplices.sort_unstable();
    simplices
}

fn triangulated<const D: usize>(
    points: &[[f64; D]],
    random: &mut Lcg,
) -> Result<Delaunay<D>, AssertionError>
where
    Delaunay<D>: Predicates<D>,
{
    let delaunay = Delaunay::new(coordinates(points))?;
    check(&delaunay)?;
    (0..points.len()).for_each(|node| {
        assert!(delaunay.nodes.contains(&node));
        (0..delaunay.len())
            .filter(|&simplex| !delaunay.nodes(simplex).contains(&node))
            .for_each(|simplex| assert!(!delaunay.conflicts(simplex, node, &delaunay.points[node])))
    });
    let mut order: Vec<usize> = (0..points.len()).collect();
    (1..order.len())
        .rev()
        .for_each(|i| order.swap(i, (random.bits() % (i as u64 + 1)) as usize));
    let shuffled = Delaunay::build(coordinates(points), order)?;
    check(&shuffled)?;
    assert_eq!(simplices(&shuffled), simplices(&delaunay));
    Ok(delaunay)
}

fn volume<const D: usize>(delaunay: &Delaunay<D>, points: &[[i64; D]]) -> i64
where
    Delaunay<D>: Predicates<D>,
{
    (0..delaunay.len())
        .filter(|&simplex| delaunay.infinite(simplex).is_none())
        .map(|simplex| {
            let corners: Vec<[i64; D]> = delaunay
                .nodes(simplex)
                .iter()
                .map(|&node| points[node])
                .collect();
            let determinant = determinant(&corners);
            assert!(determinant > 0);
            determinant
        })
        .sum()
}

fn random_points<const D: usize>() -> Result<(), AssertionError>
where
    Delaunay<D>: Predicates<D>,
{
    let mut random = Lcg(11);
    for _ in 0..20 {
        let points: Vec<[f64; D]> = (0..60).map(|_| from_fn(|_| random.unit())).collect();
        triangulated(&points, &mut random)?;
    }
    Ok(())
}

fn lattices<const D: usize>(factorial: i64) -> Result<(), AssertionError>
where
    Delaunay<D>: Predicates<D>,
{
    let (points, _) = lattice::<D>();
    let delaunay = triangulated(&floats(&points), &mut Lcg(12))?;
    assert_eq!(volume(&delaunay, &points), factorial * CELLS.pow(D as u32));
    Ok(())
}

#[test]
fn random_points_in_the_plane_are_triangulated() -> Result<(), AssertionError> {
    random_points::<2>()?;
    Ok(())
}

#[test]
fn random_points_in_space_are_triangulated() -> Result<(), AssertionError> {
    random_points::<3>()?;
    Ok(())
}

#[test]
fn a_square_lattice_is_triangulated_with_no_gap_or_overlap() -> Result<(), AssertionError> {
    lattices::<2>(2)?;
    Ok(())
}

#[test]
fn a_cubic_lattice_is_triangulated_with_no_gap_or_overlap() -> Result<(), AssertionError> {
    lattices::<3>(6)?;
    Ok(())
}

#[test]
fn points_that_are_all_cocircular_are_triangulated() -> Result<(), AssertionError> {
    let points: Vec<[i64; 2]> = (-25..=25)
        .flat_map(|x| (-25..=25).map(move |y| [x, y]))
        .filter(|[x, y]| x * x + y * y == 625)
        .collect();
    assert_eq!(points.len(), 20);
    let delaunay = triangulated(&floats(&points), &mut Lcg(13))?;
    assert_eq!(
        (0..delaunay.len())
            .filter(|&simplex| delaunay.infinite(simplex).is_none())
            .count(),
        points.len() - 2
    );
    Ok(())
}

#[test]
fn points_that_are_all_cospherical_are_triangulated() -> Result<(), AssertionError> {
    let points: Vec<[i64; 3]> = (-3..=3)
        .flat_map(|x| (-3..=3).flat_map(move |y| (-3..=3).map(move |z| [x, y, z])))
        .filter(|[x, y, z]| x * x + y * y + z * z == 9)
        .collect();
    assert_eq!(points.len(), 30);
    triangulated(&floats(&points), &mut Lcg(14))?;
    Ok(())
}

#[test]
fn points_in_one_plane_but_one_are_triangulated_from_it() -> Result<(), AssertionError> {
    let mut points: Vec<[i64; 3]> = (0..=4)
        .flat_map(|x| (0..=4).map(move |y| [x, y, 0]))
        .collect();
    points.push([1, 2, 3]);
    let delaunay = triangulated(&floats(&points), &mut Lcg(15))?;
    assert_eq!(volume(&delaunay, &points), 2 * 16 * 3);
    Ok(())
}

#[test]
fn a_point_given_twice_is_an_error_naming_both() {
    let mut points: Vec<[f64; 3]> = floats(&lattice::<3>().0);
    points.push(points[37]);
    assert_eq!(
        Delaunay::new(coordinates(&points)).err(),
        Some(DelaunayError::Duplicate([37, 125]))
    );
    assert_eq!(
        Delaunay::new(coordinates(&[
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-0.0, 0.0]
        ]))
        .err(),
        Some(DelaunayError::Duplicate([0, 3]))
    );
}

#[test]
fn a_slot_has_a_new_generation_exactly_when_its_simplex_changes_and_the_slots_stay_consistent()
-> Result<(), AssertionError> {
    let mut random = Lcg(11);
    let points: Vec<[f64; 3]> = (0..300).map(|_| from_fn(|_| random.unit())).collect();
    let mut delaunay = Delaunay::try_from(coordinates(&points[..100]))?;
    let (mut hint, mut changed, mut freed, mut reused, mut walked) = (0, 0, 0, 0, 0);
    for point in &points[100..] {
        let node = delaunay.points.len();
        delaunay.points.push((*point).into());
        let before: Vec<(Option<Vec<usize>>, u32)> = (0..delaunay.len())
            .map(|slot| {
                (
                    delaunay.alive(slot).then(|| delaunay.nodes(slot).to_vec()),
                    delaunay.generation[slot],
                )
            })
            .collect();
        let free = delaunay.free.len();
        delaunay.created.clear();
        hint = delaunay.add(node, hint)?;
        slots(&delaunay);
        if let Some(&dead) = delaunay.free.first() {
            (0..delaunay.points.len()).for_each(|other| {
                let found = delaunay.walk(&delaunay.points[other].clone(), dead);
                assert!(
                    delaunay.alive(found),
                    "a walk from a freed slot ended in one"
                );
            });
            walked += 1;
        }
        reused += usize::from(delaunay.free.len() < free);
        freed += usize::from(delaunay.free.len() > free);
        before
            .iter()
            .enumerate()
            .for_each(|(slot, (nodes, generation))| {
                let now = delaunay.alive(slot).then(|| delaunay.nodes(slot).to_vec());
                assert_eq!(
                    *nodes == now,
                    *generation == delaunay.generation[slot],
                    "slot {slot}"
                );
                changed += usize::from(*nodes != now);
            });
        assert!(
            (before.len()..delaunay.len()).all(|slot| delaunay.created.contains(&slot)),
            "a slot that is new is not in the list of those made"
        );
        assert!(
            delaunay
                .created
                .iter()
                .all(|&slot| !delaunay.alive(slot) || delaunay.nodes(slot).contains(&node)),
            "a slot that was made does not hold the node"
        );
    }
    assert!(
        changed > 1000 && freed > 0 && reused > 0 && walked > 0,
        "{changed} {freed} {reused} {walked}"
    );
    check(&delaunay)?;
    Ok(())
}
