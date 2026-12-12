use super::incircle_perturbed_planar;
use crate::geometry::predicates::test::Lcg;
use core::{array::from_fn, cmp::Ordering};

fn reference(points: [[i128; 2]; 4], ranks: [usize; 4]) -> Ordering {
    let rows = from_fn::<_, 4, _>(|i| {
        let [x, y] = points[i];
        let raised = 1i128 << (20 * (3 - ranks[i]));
        [x, y, (x * x + y * y) * (1i128 << 90) + raised, 1]
    });
    let edges = from_fn(|i| from_fn::<_, 3, _>(|j| rows[i][j] - rows[3][j]));
    let [u, v, w] = edges;
    (u[0] * (v[1] * w[2] - v[2] * w[1])
        + u[1] * (v[2] * w[0] - v[0] * w[2])
        + u[2] * (v[0] * w[1] - v[1] * w[0]))
        .cmp(&0)
}

#[test]
fn small_lattice_points_match_the_perturbation_carried_out() {
    let mut random = Lcg(31);
    let mut tied = 0;
    (0..20000).for_each(|_| {
        let points = [0; 4].map(|_| [0; 2].map(|_| random.integer(1)));
        let mut ranks = [0, 1, 2, 3];
        (1..4).rev().for_each(|i| {
            ranks.swap(i, (random.bits() % (i as u64 + 1)) as usize);
        });
        let [a, b, c, d] = points.map(|point| point.map(|x| x as f64));
        let expected = reference(points.map(|point| point.map(i128::from)), ranks);
        assert_eq!(incircle_perturbed_planar(a, b, c, d, ranks), expected);
        tied += usize::from(
            expected != Ordering::Equal
                && super::incircle_metric(a, b, c, d, [1.0, 0.0, 1.0]) == Ordering::Equal,
        );
    });
    assert!(tied > 500)
}
