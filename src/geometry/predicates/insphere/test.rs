use super::{exact, filtered, insphere, value};
use crate::geometry::predicates::{expansion::Expansion, orient3d, test::Lcg};
use core::{array::from_fn, cmp::Ordering};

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
            let sign = if column % 2 == 0 { 1 } else { -1 };
            sign * rows[0][column] * determinant(&minor)
        })
        .sum()
}

fn reference(points: [[i64; 3]; 5]) -> Ordering {
    let rows: Vec<Vec<i128>> = points
        .iter()
        .map(|point| {
            let [x, y, z] = point.map(i128::from);
            vec![x, y, z, x * x + y * y + z * z, 1]
        })
        .collect();
    determinant(&rows).cmp(&0)
}

fn floats(points: [[i64; 3]; 5]) -> [[f64; 3]; 5] {
    points.map(|point| point.map(|x| x as f64))
}

fn sign(points: [[f64; 3]; 5]) -> Ordering {
    let [a, b, c, d, e] = points.map(Into::into);
    insphere(&a, &b, &c, &d, &e)
}

fn corner(index: usize) -> [f64; 3] {
    from_fn(|axis| ((index >> axis) & 1) as f64)
}

#[test]
fn a_point_inside_a_positively_oriented_sphere_is_positive() {
    let [a, b, c, d] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ];
    assert_eq!(
        orient3d(&a.into(), &b.into(), &c.into(), &d.into()),
        Ordering::Greater
    );
    assert_eq!(sign([a, b, c, d, [0.5, 0.5, -0.5]]), Ordering::Greater);
    assert_eq!(sign([a, b, c, d, [2.0, 2.0, 2.0]]), Ordering::Less);
    assert_eq!(sign([a, b, c, d, [1.0, 1.0, -1.0]]), Ordering::Equal);
}

#[test]
fn swapping_any_two_points_reverses_the_sign() {
    let mut random = Lcg(1);
    (0..500).for_each(|_| {
        let points: [[f64; 3]; 5] = from_fn(|_| from_fn(|_| random.unit()));
        let expected = sign(points).reverse();
        (0..5).for_each(|i| {
            (i + 1..5).for_each(|j| {
                let mut swapped = points;
                swapped.swap(i, j);
                assert_eq!(sign(swapped), expected);
            })
        })
    })
}

#[test]
fn any_five_corners_of_a_cube_are_exactly_cospherical() {
    (0..8_usize.pow(5)).for_each(|choice| {
        let points = from_fn(|i| corner((choice >> (3 * i)) & 7).map(|x| 0.1 + 0.7 * x));
        assert_eq!(sign(points), Ordering::Equal);
    })
}

#[test]
fn the_smallest_step_off_the_sphere_is_seen() {
    let [a, b, c, d, e] = [0, 1, 2, 4, 7].map(corner);
    let oriented = orient3d(&a.into(), &b.into(), &c.into(), &d.into());
    let (inward, outward) = if oriented == Ordering::Greater {
        (Ordering::Greater, Ordering::Less)
    } else {
        (Ordering::Less, Ordering::Greater)
    };
    assert_eq!(sign([a, b, c, d, e]), Ordering::Equal);
    assert_eq!(sign([a, b, c, d, [1.0_f64.next_down(), 1.0, 1.0]]), inward);
    assert_eq!(sign([a, b, c, d, [1.0_f64.next_up(), 1.0, 1.0]]), outward);
}

#[test]
fn the_filter_is_never_wrong() {
    let mut random = Lcg(2);
    let mut decided = 0;
    (0..20000).for_each(|_| {
        let points = from_fn(|_| from_fn(|_| random.unit()));
        if let Some(found) = filtered(points) {
            assert_eq!(found, exact(points));
            decided += 1;
        }
    });
    assert!(decided > 19000);
}

#[test]
fn nearly_cospherical_integer_points_match_128_bit_arithmetic() {
    let mut random = Lcg(3);
    let (mut undecided, mut zero) = (0, 0);
    (0..5000).for_each(|_| {
        let radius = random.integer(15).abs() + 1;
        let center: [i64; 3] = from_fn(|_| random.integer(18));
        let mut points: [[i64; 3]; 5] = from_fn(|_| {
            let mut offset = [3, 4, 5].map(|x| x * radius);
            offset.rotate_left((random.bits() % 3) as usize);
            from_fn(|i| {
                center[i]
                    + if random.bits().is_multiple_of(2) {
                        offset[i]
                    } else {
                        -offset[i]
                    }
            })
        });
        points[4][(random.bits() % 3) as usize] += random.integer(1);
        let expected = reference(points);
        assert_eq!(exact(floats(points)), expected);
        assert_eq!(sign(floats(points)), expected);
        undecided += filtered(floats(points)).is_none() as usize;
        zero += (expected == Ordering::Equal) as usize;
    });
    assert!(undecided > 1000);
    assert!(zero > 1000);
}

#[test]
fn one_step_off_random_spheres_is_decided_exactly() {
    let mut random = Lcg(5);
    let (mut spheres, mut undecided) = (0, 0);
    (0..5000).for_each(|_| {
        let radius = random.integer(15).abs() + 1;
        let center: [i64; 3] = from_fn(|_| random.integer(18));
        let offsets: [[i64; 3]; 5] = from_fn(|_| {
            let mut offset = [3, 4, 5].map(|x| x * radius);
            offset.rotate_left((random.bits() % 3) as usize);
            offset.map(|x| {
                if random.bits().is_multiple_of(2) {
                    x
                } else {
                    -x
                }
            })
        });
        let mut points = floats(offsets.map(|offset| from_fn(|i| center[i] + offset[i])));
        let [a, b, c, d, _] = points.map(Into::into);
        let oriented = orient3d(&a, &b, &c, &d);
        if oriented == Ordering::Equal {
            return;
        }
        spheres += 1;
        assert_eq!(sign(points), Ordering::Equal);
        let axis = (random.bits() % 3) as usize;
        let on = points[4][axis];
        for (stepped, away) in [(on.next_up(), 1), (on.next_down(), -1)] {
            points[4][axis] = stepped;
            let expected = if away * offsets[4][axis].signum() > 0 {
                oriented.reverse()
            } else {
                oriented
            };
            assert_eq!(sign(points), expected);
            undecided += filtered(points).is_none() as usize;
        }
    });
    assert!(spheres > 1000);
    assert!(undecided > 1000);
}

#[test]
fn large_integer_points_match_128_bit_arithmetic() {
    let mut random = Lcg(4);
    (0..2000).for_each(|_| {
        let points = from_fn(|_| from_fn(|_| random.integer(20)));
        let expected = reference(points);
        assert_eq!(exact(floats(points)), expected);
        assert_eq!(sign(floats(points)), expected);
    })
}

fn awkward(random: &mut Lcg) -> f64 {
    [0.0, 0.1, 0.2, 0.3, 0.7, 1.0 / 3.0, 1e8 + 0.1, 1e-9][(random.bits() % 8) as usize]
}

#[test]
fn corners_of_a_box_are_cospherical_whatever_their_coordinates_round_to() {
    let mut random = Lcg(41);
    (0..3000).for_each(|_| {
        let [low, high]: [[f64; 3]; 2] = from_fn(|_| from_fn(|_| awkward(&mut random)));
        let corners: [[f64; 3]; 5] = from_fn(|_| {
            from_fn(|axis| {
                if random.bits().is_multiple_of(2) {
                    low[axis]
                } else {
                    high[axis]
                }
            })
        });
        assert_eq!(exact(corners), Ordering::Equal);
        assert_eq!(value::<Expansion>(corners).sign(), Ordering::Equal)
    })
}

#[test]
fn points_with_three_values_in_a_coordinate_are_decided_as_without_the_shortcut() {
    let mut random = Lcg(42);
    let (mut zero, mut other) = (0, 0);
    (0..6000).for_each(|_| {
        let choices: [[f64; 3]; 3] = from_fn(|_| from_fn(|_| awkward(&mut random)));
        let points: [[f64; 3]; 5] =
            from_fn(|_| from_fn(|axis| choices[(random.bits() % 3) as usize][axis]));
        let sign = exact(points);
        assert_eq!(sign, value::<Expansion>(points).sign());
        if sign == Ordering::Equal {
            zero += 1
        } else {
            other += 1
        }
    });
    assert!(zero > 100 && other > 100)
}
