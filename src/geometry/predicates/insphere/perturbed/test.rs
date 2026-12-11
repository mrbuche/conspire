use super::insphere_perturbed;
use crate::geometry::predicates::{insphere, test::Lcg};
use core::{array::from_fn, cmp::Ordering};

fn sign(points: [[i64; 3]; 5], ranks: [usize; 5]) -> Ordering {
    let [a, b, c, d, e] = points.map(|point| point.map(|x| x as f64).into());
    insphere_perturbed(&a, &b, &c, &d, &e, ranks)
}

fn determinant(rows: &[Vec<i128>]) -> i128 {
    if rows.is_empty() {
        return 1;
    }
    (0..rows.len())
        .map(|column| {
            let minor: Vec<Vec<i128>> = rows[1..]
                .iter()
                .map(|row| {
                    let mut row = row.clone();
                    row.remove(column);
                    row
                })
                .collect();
            let sign = if column.is_multiple_of(2) { 1 } else { -1 };
            sign * rows[0][column] * determinant(&minor)
        })
        .sum()
}

fn reference(points: [[i64; 3]; 5], ranks: [usize; 5]) -> Ordering {
    let rows: Vec<Vec<i128>> = (0..5)
        .map(|i| {
            let [x, y, z] = points[i].map(i128::from);
            let after = ranks.iter().filter(|&&rank| rank > ranks[i]).count();
            let raise = 1000_i128.pow(after as u32);
            vec![x, y, z, ((x * x + y * y + z * z) << 60) + raise, 1]
        })
        .collect();
    determinant(&rows).cmp(&0)
}

fn coplanar(points: [[i64; 3]; 5]) -> bool {
    let [a, b, c, d, e] = points.map(|point| point.map(i128::from));
    let others: [[i128; 3]; 4] = [b, c, d, e].map(|point| from_fn(|i| point[i] - a[i]));
    [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        .iter()
        .all(|three| determinant(&three.map(|i| others[i].to_vec())) == 0)
}

fn lattice(random: &mut Lcg, size: u64) -> [[i64; 3]; 5] {
    let mut points = [[0; 3]; 5];
    let mut found = 0;
    while found < 5 {
        let point = from_fn(|_| (random.bits() % size) as i64);
        if !points[..found].contains(&point) {
            points[found] = point;
            found += 1;
        }
    }
    points
}

fn ranks(random: &mut Lcg) -> [usize; 5] {
    let mut ranks = [3, 14, 15, 92, 653];
    (1..5).rev().for_each(|i| {
        ranks.swap(i, (random.bits() % (i as u64 + 1)) as usize);
    });
    ranks
}

#[test]
fn the_lowest_rank_is_raised_out_of_the_sphere() {
    let points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 1, -1]];
    assert_eq!(sign(points, [1, 2, 3, 4, 0]), Ordering::Less);
}

#[test]
fn points_off_the_sphere_ignore_their_ranks() {
    let mut random = Lcg(1);
    let mut off = 0;
    (0..2000).for_each(|_| {
        let points = lattice(&mut random, 5);
        let [a, b, c, d, e] = points.map(|point| point.map(|x| x as f64).into());
        let plain = insphere(&a, &b, &c, &d, &e);
        if plain != Ordering::Equal {
            assert_eq!(sign(points, ranks(&mut random)), plain);
            off += 1;
        }
    });
    assert!(off > 1000);
}

#[test]
fn it_matches_the_perturbation_carried_out_in_numbers() {
    let mut random = Lcg(2);
    let (mut ties, mut flat) = (0, 0);
    (0..20000).for_each(|_| {
        let points = lattice(&mut random, 3);
        let ranks = ranks(&mut random);
        let found = sign(points, ranks);
        if coplanar(points) {
            assert_eq!(found, Ordering::Equal);
            flat += 1;
        } else {
            assert_ne!(found, Ordering::Equal);
            assert_eq!(found, reference(points, ranks));
            let [a, b, c, d, e] = points.map(|point| point.map(|x| x as f64).into());
            ties += usize::from(insphere(&a, &b, &c, &d, &e) == Ordering::Equal);
        }
    });
    assert!(ties > 1000);
    assert!(flat > 100);
}

#[test]
fn swapping_two_points_with_their_ranks_reverses_the_sign() {
    let mut random = Lcg(3);
    (0..2000).for_each(|_| {
        let points = lattice(&mut random, 2);
        let ranks = ranks(&mut random);
        let expected = sign(points, ranks).reverse();
        (0..5).for_each(|i| {
            (i + 1..5).for_each(|j| {
                let (mut points, mut ranks) = (points, ranks);
                points.swap(i, j);
                ranks.swap(i, j);
                assert_eq!(sign(points, ranks), expected);
            })
        })
    })
}
