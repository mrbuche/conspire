use super::{hilbert, insertion_order, round};
use crate::geometry::{Coordinates, predicates::test::Lcg};
use core::array::from_fn;

fn curve<const D: usize>(bits: u32) {
    let side = 1u32 << bits;
    let mut cells: Vec<(u64, [u32; D])> = (0..side.pow(D as u32))
        .map(|mut number| {
            let cell = from_fn(|_| {
                let index = number % side;
                number /= side;
                index
            });
            (hilbert(cell, bits), cell)
        })
        .collect();
    cells.sort_unstable();
    cells
        .iter()
        .enumerate()
        .for_each(|(place, &(key, _))| assert_eq!(key, place as u64));
    cells.windows(2).for_each(|pair| {
        let steps: u32 = (0..D)
            .map(|axis| pair[0].1[axis].abs_diff(pair[1].1[axis]))
            .sum();
        assert_eq!(steps, 1)
    })
}

#[test]
fn the_hilbert_curve_steps_from_each_cell_to_a_neighbor() {
    curve::<2>(5);
    curve::<3>(4)
}

#[test]
fn about_half_of_the_points_are_in_the_last_round_and_a_quarter_in_the_one_before() {
    let count = |wanted: u32| (0..10000).filter(|&point| round(point) == wanted).count();
    assert!(count(0).abs_diff(5000) < 200);
    assert!(count(1).abs_diff(2500) < 150);
}

#[test]
fn every_point_is_inserted_once_and_near_the_one_before_it() {
    let mut random = Lcg(17);
    let points: Vec<[f64; 3]> = (0..4000).map(|_| from_fn(|_| random.unit())).collect();
    let coordinates: Coordinates<3> = points.iter().map(|&point| point.into()).collect();
    let order = insertion_order(&coordinates);
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert!(sorted.into_iter().eq(0..points.len()));
    let travel = |order: &[usize]| -> f64 {
        order
            .windows(2)
            .map(|pair| {
                (0..3)
                    .map(|axis| (points[pair[0]][axis] - points[pair[1]][axis]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .sum()
    };
    assert!(travel(&order) < 0.25 * travel(&(0..points.len()).collect::<Vec<_>>()))
}

#[test]
fn points_that_coincide_or_are_not_finite_are_still_each_ordered() {
    let same: Coordinates<2> = [[1.0, 1.0]; 5].into_iter().map(|p| p.into()).collect();
    let wild: Coordinates<2> = [[f64::NAN, 0.0], [f64::INFINITY, 1.0], [-1e308, 1e308]]
        .into_iter()
        .map(|p| p.into())
        .collect();
    [(same, 5), (wild, 3)]
        .into_iter()
        .for_each(|(points, count)| {
            let mut order = insertion_order(&points);
            order.sort_unstable();
            assert!(order.into_iter().eq(0..count))
        })
}
