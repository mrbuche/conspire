use super::{Placed, insphere_perturbed_placed, orient3d_placed};
use crate::geometry::{
    Coordinate,
    predicates::{insphere_perturbed, orient3d, test::Lcg},
};
use core::f64::consts::TAU;
use core::{array::from_fn, cmp::Ordering};

#[derive(Clone)]
struct Exact {
    ends: [Coordinate<3>; 2],
    fraction: f64,
    scaled: [i128; 3],
}

fn exact(random: &mut Lcg, offset: i64, spread: u32, bits: u32) -> Exact {
    let [a, b]: [[i64; 3]; 2] = from_fn(|_| from_fn(|_| random.integer(spread)));
    let steps = (random.bits() % ((1 << bits) + 1)) as i64;
    Exact {
        ends: [a, b].map(|end| end.map(|x| (offset + x) as f64).into()),
        fraction: steps as f64 / (1_u64 << bits) as f64,
        scaled: from_fn(|axis| ((a[axis] << bits) + steps * (b[axis] - a[axis])) as i128),
    }
}

impl Exact {
    fn placed(&self) -> Placed<'_> {
        Placed::Between {
            ends: [&self.ends[0], &self.ends[1]],
            fraction: self.fraction,
        }
    }
    fn rounded(&self) -> Coordinate<3> {
        let [a, b] = &self.ends;
        a + &(b - a) * self.fraction
    }
}

fn determinant(rows: &[Vec<i128>]) -> i128 {
    if rows.len() == 1 {
        return rows[0][0];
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
            let term = rows[0][column] * determinant(&minor);
            if column % 2 == 0 { term } else { -term }
        })
        .sum()
}

fn from_last<const N: usize>(points: &[Exact; N], lifted: bool) -> Ordering {
    let last = points[N - 1].scaled;
    let rows: Vec<Vec<i128>> = points[..N - 1]
        .iter()
        .map(|point| {
            let mut row: Vec<i128> = (0..3).map(|axis| point.scaled[axis] - last[axis]).collect();
            if lifted {
                row.push(row.iter().map(|x| x * x).sum());
            }
            row
        })
        .collect();
    determinant(&rows).cmp(&0)
}

fn point(x: f64, y: f64, z: f64) -> Coordinate<3> {
    [x, y, z].into()
}

#[test]
fn orientation_matches_integer_arithmetic_where_rounding_would_not() {
    let mut random = Lcg(1);
    let mut misled = 0;
    (0..5000).for_each(|_| {
        let mut points: [Exact; 4] = from_fn(|_| exact(&mut random, 1 << 44, 3, 14));
        if random.bits().is_multiple_of(2) {
            points[3] = points[random.bits() as usize % 3].clone();
        }
        let [a, b, c, d] = points.each_ref().map(Exact::placed);
        let expected = from_last(&points, false);
        assert_eq!(orient3d_placed(a, b, c, d), expected);
        let [a, b, c, d] = points.each_ref().map(Exact::rounded);
        misled += usize::from(orient3d(&a, &b, &c, &d) != expected);
    });
    assert!(misled > 0);
}

#[test]
fn a_point_in_a_sphere_matches_integer_arithmetic() {
    let mut random = Lcg(2);
    (0..3000).for_each(|_| {
        let points: [Exact; 5] = from_fn(|_| exact(&mut random, 1 << 44, 3, 12));
        let expected = from_last(&points, true);
        if expected != Ordering::Equal {
            let [a, b, c, d, e] = points.each_ref().map(Exact::placed);
            assert_eq!(
                insphere_perturbed_placed(a, b, c, d, e, [0, 1, 2, 3, 4]),
                expected
            );
        }
    })
}

#[test]
fn a_point_of_an_edge_is_exactly_on_the_plane_of_a_face() {
    let mut random = Lcg(3);
    let mut misled = 0;
    (0..2000).for_each(|_| {
        let [a, b, c] = from_fn(|_| point(random.unit(), random.unit(), random.unit()));
        let fraction = random.unit();
        let between = Placed::Between {
            ends: [&b, &c],
            fraction,
        };
        assert_eq!(
            orient3d_placed(
                Placed::Given(&a),
                Placed::Given(&b),
                Placed::Given(&c),
                between
            ),
            Ordering::Equal
        );
        let rounded = &b + &(&c - &b) * fraction;
        misled += usize::from(orient3d(&a, &b, &c, &rounded) != Ordering::Equal);
    });
    assert!(misled > 0);
}

#[test]
fn a_level_face_is_exactly_level() {
    let (a, b, c, d) = (
        point(0.1, 0.2, 0.7),
        point(0.9, 0.3, 0.7),
        point(0.4, 0.8, 0.7),
        point(0.6, 0.6, 0.7),
    );
    let between = Placed::Between {
        ends: [&a, &b],
        fraction: 0.3,
    };
    let given = [&b, &c, &d].map(Placed::Given);
    assert_eq!(
        orient3d_placed(between, given[0], given[1], given[2]),
        Ordering::Equal
    );
    assert_eq!(
        insphere_perturbed_placed(
            between,
            given[0],
            given[1],
            given[2],
            Placed::Given(&a),
            [0, 1, 2, 3, 4]
        ),
        Ordering::Equal
    );
}

#[test]
fn cospherical_points_are_ordered_as_given_ones_are() {
    let corners: [Coordinate<3>; 8] =
        from_fn(|corner| from_fn(|axis| ((corner >> axis) & 1) as f64).into());
    let around: [[Coordinate<3>; 2]; 8] =
        from_fn(|corner| [-0.25, 0.25].map(|step| &corners[corner] + &Coordinate::from([step; 3])));
    let halfway: [Placed; 8] = from_fn(|corner| Placed::Between {
        ends: [&around[corner][0], &around[corner][1]],
        fraction: 0.5,
    });
    let mut random = Lcg(4);
    let mut decided = 0;
    (0..2000).for_each(|_| {
        let chosen: [usize; 5] = from_fn(|_| random.bits() as usize % 8);
        let ranks: [usize; 5] = from_fn(|i| chosen[i] * 5 + i);
        let [a, b, c, d, e] = chosen.map(|corner| &corners[corner]);
        let expected = insphere_perturbed(a, b, c, d, e, ranks);
        let [a, b, c, d, e] = chosen.map(|corner| halfway[corner]);
        assert_eq!(insphere_perturbed_placed(a, b, c, d, e, ranks), expected);
        decided += usize::from(expected != Ordering::Equal);
    });
    assert!(decided > 0);
}

#[test]
fn swapping_two_points_reverses_the_sign() {
    let mut random = Lcg(5);
    (0..500).for_each(|_| {
        let points: [Exact; 5] = from_fn(|_| exact(&mut random, 0, 4, 10));
        let [a, b, c, d, e] = points.each_ref().map(Exact::placed);
        assert_eq!(
            orient3d_placed(b, a, c, d),
            orient3d_placed(a, b, c, d).reverse()
        );
        assert_eq!(
            insphere_perturbed_placed(b, a, c, d, e, [1, 0, 2, 3, 4]),
            insphere_perturbed_placed(a, b, c, d, e, [0, 1, 2, 3, 4]).reverse()
        );
    })
}

fn still(end: &Coordinate<3>) -> Placed<'_> {
    Placed::Between {
        ends: [end, end],
        fraction: 0.3,
    }
}

#[test]
fn points_nearly_on_a_plane_or_a_sphere_are_decided_as_given_ones_are() {
    let mut random = Lcg(6);
    let (mut aside, mut inside) = (0, 0);
    (0..500).for_each(|_| {
        let [a, b, c] = from_fn(|_| point(random.unit(), random.unit(), random.unit()));
        let (s, t) = (random.unit(), random.unit());
        let d = &a + &(&b - &a) * s + &(&c - &a) * t;
        let expected = orient3d(&a, &b, &c, &d);
        assert_eq!(
            orient3d_placed(still(&a), still(&b), still(&c), still(&d)),
            expected
        );
        aside += usize::from(expected != Ordering::Equal);
        let on_sphere: [Coordinate<3>; 5] = from_fn(|_| {
            let (height, angle) = (2.0 * random.unit() - 1.0, TAU * random.unit());
            let radius = (1.0 - height * height).sqrt();
            point(radius * angle.cos(), radius * angle.sin(), height)
        });
        let [a, b, c, d, e] = on_sphere.each_ref();
        let expected = insphere_perturbed(a, b, c, d, e, [0, 1, 2, 3, 4]);
        let [a, b, c, d, e] = on_sphere.each_ref().map(still);
        assert_eq!(
            insphere_perturbed_placed(a, b, c, d, e, [0, 1, 2, 3, 4]),
            expected
        );
        inside += usize::from(expected != Ordering::Equal);
    });
    assert!(aside > 0 && inside > 0);
}

#[test]
fn a_point_at_the_far_end_of_a_long_segment_is_decided_as_the_end_is() {
    let mut random = Lcg(6);
    let mut rounded = 0;
    (0..3000).for_each(|_| {
        let near = point(random.unit(), random.unit(), random.unit());
        let far = point(
            1048576.0 + random.unit(),
            1048576.0 + random.unit(),
            1048576.0 + random.unit(),
        );
        let [c, d] = from_fn(|_| {
            point(
                1048576.0 * random.unit(),
                1048576.0 * random.unit(),
                1048576.0 * random.unit(),
            )
        });
        let (s, t) = (random.unit(), random.unit());
        let on = &far + &(&(&c - &far) * s + &(&d - &far) * t);
        let nudged = if random.bits().is_multiple_of(2) {
            on
        } else {
            &on + &point(0.0, 0.0, 1e-9)
        };
        let (f, n) = (far[0].value(), near[0].value());
        let difference = f - n;
        let beyond = f - difference;
        rounded += usize::from((f - (difference + beyond)) + (-n - beyond) != 0.0);
        let end = Placed::Between {
            ends: [&near, &far],
            fraction: 1.0,
        };
        assert_eq!(
            orient3d_placed(
                end,
                Placed::Given(&c),
                Placed::Given(&d),
                Placed::Given(&nudged)
            ),
            orient3d(&far, &c, &d, &nudged)
        );
        let start = Placed::Between {
            ends: [&near, &far],
            fraction: 0.0,
        };
        assert_eq!(
            orient3d_placed(
                start,
                Placed::Given(&c),
                Placed::Given(&d),
                Placed::Given(&nudged)
            ),
            orient3d(&near, &c, &d, &nudged)
        );
    });
    assert!(rounded > 0);
}
