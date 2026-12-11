use super::Expansion;
use core::cmp::Ordering;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn wild(&mut self) -> f64 {
        let sign = if self.next() < 0.5 { -1.0 } else { 1.0 };
        sign * self.next() * 2f64.powi((self.next() * 80.0) as i32 - 40)
    }
}

#[test]
fn a_sum_keeps_what_floating_point_would_lose() {
    let sum = Expansion::new(1e16).sum(Expansion::new(1.0));
    assert_eq!(sum.minus(Expansion::new(1e16)).sign(), Ordering::Greater);
    assert_eq!(1e16 + 1.0 - 1e16, 0.0);
}

#[test]
fn sums_and_differences_cancel_exactly() {
    let mut random = Lcg(3);
    (0..2000).for_each(|_| {
        let (a, b, c) = (random.wild(), random.wild(), random.wild());
        let total = Expansion::new(a)
            .sum(Expansion::new(b))
            .sum(Expansion::new(c));
        let back = total
            .minus(Expansion::new(c))
            .minus(Expansion::new(a))
            .minus(Expansion::new(b));
        assert_eq!(back.sign(), Ordering::Equal);
    })
}

#[test]
fn a_product_keeps_its_rounding_error() {
    let a = 1.0 + 2f64.powi(-30);
    let square = Expansion::product(a, a);
    let rounded = square.minus(Expansion::new(1.0 + 2f64.powi(-29)));
    assert_eq!(rounded.sign(), Ordering::Greater);
    assert_eq!(
        rounded.minus(Expansion::new(2f64.powi(-60))).sign(),
        Ordering::Equal
    );
}

#[test]
fn a_difference_of_squares_factors_exactly() {
    let mut random = Lcg(11);
    (0..2000).for_each(|_| {
        let (x, y) = (random.wild(), random.wild());
        let (x, y) = (Expansion::new(x), Expansion::new(y));
        let factored = x.clone().sum(y.clone()).times(&x.clone().minus(y.clone()));
        let expanded = x.times(&x).minus(y.times(&y));
        assert_eq!(factored.minus(expanded).sign(), Ordering::Equal);
    })
}

#[test]
fn the_sign_follows_the_number() {
    let mut random = Lcg(5);
    (0..2000).for_each(|_| {
        let (a, b) = (random.wild(), random.wild());
        let difference = Expansion::difference(a, b);
        let expected = a.partial_cmp(&b).unwrap();
        assert_eq!(difference.sign(), expected);
        assert_eq!(difference.negated().sign(), expected.reverse());
    })
}

fn is_nonoverlapping(expansion: &Expansion) -> bool {
    expansion.0.windows(2).all(|pair| {
        let bits = pair[1].to_bits();
        let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
        pair[0].abs() < 2f64.powi(exponent + mantissa.trailing_zeros() as i32)
    })
}

fn integer(random: &mut Lcg) -> (Expansion, i128) {
    (0..4).fold((Expansion::new(0.0), 0), |(expansion, total), _| {
        let digit = (random.next() * 2048.0) as i128 - 1024;
        let term = digit << ((random.next() * 40.0) as u32);
        (expansion.sum(Expansion::new(term as f64)), total + term)
    })
}

fn value(expansion: &Expansion) -> i128 {
    expansion.0.iter().map(|&component| component as i128).sum()
}

#[test]
fn long_sums_and_products_match_128_bit_arithmetic() {
    let mut random = Lcg(7);
    let mut longest = 0;
    (0..20000).for_each(|_| {
        let [(a, m), (b, n), (c, p), (d, q)] = [0; 4].map(|_| integer(&mut random));
        let sum = a.clone().sum(b.clone());
        let other = c.clone().minus(d.clone());
        let product = sum.times(&other);
        let total = product.clone().sum(sum.clone()).minus(other.clone());
        for (expansion, expected) in [
            (&sum, m + n),
            (&other, p - q),
            (&product, (m + n) * (p - q)),
            (&total, (m + n) * (p - q) + (m + n) - (p - q)),
        ] {
            assert_eq!(value(expansion), expected);
            assert!(is_nonoverlapping(expansion));
        }
        longest = longest.max(total.len());
    });
    assert!(longest > 1);
}

fn spread(random: &mut Lcg) -> Expansion {
    (-4..4).fold(Expansion::new(0.0), |expansion, place| {
        let digit = (random.next() * 2048.0).floor() - 1024.0;
        expansion.sum(Expansion::new(digit * 2f64.powi(60 * place)))
    })
}

#[test]
fn identities_hold_for_long_expansions() {
    let mut random = Lcg(13);
    let mut longest = 0;
    (0..500).for_each(|_| {
        let (x, y) = (spread(&mut random), spread(&mut random));
        let factored = x.clone().sum(y.clone()).times(&x.clone().minus(y.clone()));
        let expanded = x.times(&x).minus(y.times(&y));
        let back = x.clone().sum(y.clone()).minus(x.clone()).minus(y.clone());
        assert!(is_nonoverlapping(&factored));
        assert!(is_nonoverlapping(&expanded));
        longest = longest.max(factored.len());
        assert_eq!(factored.minus(expanded).sign(), Ordering::Equal);
        assert_eq!(back.sign(), Ordering::Equal);
    });
    assert!(longest > 8);
}
