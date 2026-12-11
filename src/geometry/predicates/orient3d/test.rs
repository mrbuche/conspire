use super::{collinear, exact, filtered, orient3d, value};
use crate::geometry::predicates::test::Lcg;
use crate::geometry::predicates::{
    arithmetic::{Arithmetic, Unrounded},
    expansion::Expansion,
};
use core::{array::from_fn, cmp::Ordering};

fn floats(p: [i64; 3]) -> [f64; 3] {
    p.map(|x| x as f64)
}

fn reference(a: [i64; 3], b: [i64; 3], c: [i64; 3], d: [i64; 3]) -> Ordering {
    let [adx, ady, adz] = [0, 1, 2].map(|i| (a[i] - d[i]) as i128);
    let [bdx, bdy, bdz] = [0, 1, 2].map(|i| (b[i] - d[i]) as i128);
    let [cdx, cdy, cdz] = [0, 1, 2].map(|i| (c[i] - d[i]) as i128);
    let determinant = adz * (bdx * cdy - cdx * bdy)
        + bdz * (cdx * ady - adx * cdy)
        + cdz * (adx * bdy - bdx * ady);
    determinant.cmp(&0)
}

#[test]
fn a_point_below_the_plane_is_positive() {
    let (a, b, c) = (
        [0.0, 0.0, 0.0].into(),
        [1.0, 0.0, 0.0].into(),
        [0.0, 1.0, 0.0].into(),
    );
    assert_eq!(
        orient3d(&a, &b, &c, &[0.0, 0.0, -1.0].into()),
        Ordering::Greater
    );
    assert_eq!(
        orient3d(&a, &b, &c, &[0.0, 0.0, 1.0].into()),
        Ordering::Less
    );
    assert_eq!(
        orient3d(&a, &b, &c, &[0.3, 0.3, 0.0].into()),
        Ordering::Equal
    );
}

#[test]
fn swapping_two_points_reverses_the_sign_and_rotating_three_keeps_it() {
    let mut random = Lcg(1);
    (0..2000).for_each(|_| {
        let [a, b, c, d] = [0; 4].map(|_| [random.unit(), random.unit(), random.unit()].into());
        let sign = orient3d(&a, &b, &c, &d);
        assert_eq!(orient3d(&b, &a, &c, &d), sign.reverse());
        assert_eq!(orient3d(&b, &c, &a, &d), sign);
    })
}

#[test]
fn points_on_a_slanted_plane_are_exactly_coplanar() {
    let points = [
        [0.5, 0.25, 0.25],
        [0.125, 0.625, 0.25],
        [0.25, 0.25, 0.5],
        [0.5, 0.5, 0.0],
    ]
    .map(Into::into);
    assert_eq!(
        orient3d(&points[0], &points[1], &points[2], &points[3]),
        Ordering::Equal
    );
}

#[test]
fn the_filter_is_never_wrong() {
    let mut random = Lcg(2);
    (0..20000).for_each(|_| {
        let [a, b, c, d] = [0; 4].map(|_| [random.unit(), random.unit(), random.unit()]);
        if let Some(sign) = filtered(a, b, c, d) {
            assert_eq!(sign, exact(a, b, c, d));
        }
    })
}

#[test]
fn nearly_coplanar_integer_points_match_128_bit_arithmetic() {
    let mut random = Lcg(3);
    let (mut undecided, mut zero) = (0, 0);
    (0..20000).for_each(|_| {
        let [a, b, c] = [0; 3].map(|_| [0; 3].map(|_| random.integer(30)));
        let (s, t) = (random.integer(2), random.integer(2));
        let mut d: [i64; 3] = from_fn(|i| a[i] + s * (b[i] - a[i]) + t * (c[i] - a[i]));
        d[(random.bits() % 3) as usize] += random.integer(1);
        let expected = reference(a, b, c, d);
        let [fa, fb, fc, fd] = [a, b, c, d].map(floats);
        assert_eq!(exact(fa, fb, fc, fd), expected);
        assert_eq!(
            orient3d(&fa.into(), &fb.into(), &fc.into(), &fd.into()),
            expected
        );
        undecided += filtered(fa, fb, fc, fd).is_none() as usize;
        zero += (expected == Ordering::Equal) as usize;
    });
    assert!(undecided > 1000);
    assert!(zero > 1000);
}

#[test]
fn large_integer_points_match_128_bit_arithmetic() {
    let mut random = Lcg(4);
    (0..5000).for_each(|_| {
        let [a, b, c, d] = [0; 4].map(|_| [0; 3].map(|_| random.integer(37)));
        let expected = reference(a, b, c, d);
        let [a, b, c, d] = [a, b, c, d].map(floats);
        assert_eq!(exact(a, b, c, d), expected);
    })
}

#[test]
fn points_on_a_line_are_collinear_and_a_nudge_is_not() {
    let (a, b) = ([0.0, 0.0, 0.0].into(), [1.0, 2.0, 3.0].into());
    assert!(collinear(&a, &b, &[3.0, 6.0, 9.0].into()));
    assert!(!collinear(&a, &b, &[3.0, 6.0, 9.0 + 2e-15].into()));
    assert!(collinear(&a, &a, &b));
}

#[test]
fn collinearity_of_large_integer_points_matches_128_bit_arithmetic() {
    let mut random = Lcg(6);
    let (mut lines, mut nudged) = (0, 0);
    (0..5000).for_each(|_| {
        let a = [0; 3].map(|_| random.integer(30));
        let direction = [0; 3].map(|_| random.integer(8));
        let (s, t) = (random.integer(3), random.integer(3));
        let b: [i64; 3] = from_fn(|i| a[i] + s * direction[i]);
        let mut c: [i64; 3] = from_fn(|i| a[i] + t * direction[i]);
        c[(random.bits() % 3) as usize] += random.integer(1);
        let [u, v]: [[i128; 3]; 2] = [b, c].map(|p| from_fn(|i| (p[i] - a[i]) as i128));
        let expected =
            u[1] * v[2] == u[2] * v[1] && u[2] * v[0] == u[0] * v[2] && u[0] * v[1] == u[1] * v[0];
        lines += expected as usize;
        nudged += !expected as usize;
        let [a, b, c] = [a, b, c].map(floats);
        assert_eq!(collinear(&a.into(), &b.into(), &c.into()), expected);
    });
    assert!(lines > 500 && nudged > 500);
}

#[test]
fn small_whole_numbers_are_decided_without_expansions() {
    let mut random = Lcg(21);
    let mut zero = 0;
    (0..5000).for_each(|_| {
        let [a, b, c, d] = [0; 4].map(|_| [0; 3].map(|_| random.integer(2) as f64));
        let found = value::<Unrounded>(a, b, c, d).certain_sign();
        assert_eq!(found, Some(value::<Expansion>(a, b, c, d).sign()));
        zero += usize::from(found == Some(Ordering::Equal));
    });
    assert!(zero > 100);
}

#[test]
fn numbers_too_long_to_stay_exact_are_left_to_expansions() {
    let mut random = Lcg(22);
    (0..1000).for_each(|_| {
        let [a, b, c, d] = [0; 4].map(|_| [0; 3].map(|_| random.integer(40) as f64));
        assert_eq!(value::<Unrounded>(a, b, c, d).certain_sign(), None);
    });
}

fn awkward(random: &mut Lcg) -> f64 {
    [0.0, 0.1, 0.2, 0.3, 0.7, 1.0 / 3.0, 1e8 + 0.1, 1e-9][(random.bits() % 8) as usize]
}

#[test]
fn points_coplanar_by_inspection_are_exactly_coplanar_whatever_their_coordinates_round_to() {
    let mut random = Lcg(43);
    (0..3000).for_each(|case| {
        let points: [[f64; 3]; 4] = if case % 2 == 0 {
            let [low, high]: [[f64; 3]; 2] = from_fn(|_| from_fn(|_| awkward(&mut random)));
            let axis = (random.bits() % 3) as usize;
            let positions: [[f64; 2]; 2] = from_fn(|_| from_fn(|_| awkward(&mut random)));
            from_fn(|_| {
                let [i, j] = [(axis + 1) % 3, (axis + 2) % 3];
                let mut point = [0.0; 3];
                let position = positions[(random.bits() % 2) as usize];
                (point[i], point[j]) = (position[0], position[1]);
                point[axis] = [low[axis], high[axis]][(random.bits() % 2) as usize];
                point
            })
        } else {
            let axis = (random.bits() % 3) as usize;
            let fixed = awkward(&mut random);
            from_fn(|_| {
                let mut point: [f64; 3] = from_fn(|_| awkward(&mut random));
                point[axis] = fixed;
                point
            })
        };
        let [a, b, c, d] = points;
        assert_eq!(exact(a, b, c, d), Ordering::Equal);
        assert_eq!(value::<Expansion>(a, b, c, d).sign(), Ordering::Equal)
    })
}

#[test]
fn points_not_coplanar_by_inspection_are_decided_as_without_the_shortcut() {
    let mut random = Lcg(44);
    let (mut zero, mut other) = (0, 0);
    (0..6000).for_each(|_| {
        let values: [[f64; 3]; 3] = from_fn(|_| from_fn(|_| awkward(&mut random)));
        let [a, b, c, d]: [[f64; 3]; 4] =
            from_fn(|_| from_fn(|axis| values[(random.bits() % 3) as usize][axis]));
        let sign = exact(a, b, c, d);
        assert_eq!(sign, value::<Expansion>(a, b, c, d).sign());
        if sign == Ordering::Equal {
            zero += 1
        } else {
            other += 1
        }
    });
    assert!(zero > 100 && other > 100)
}
