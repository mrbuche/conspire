use crate::{math::Scalar, mechanics::ReferenceCoordinate};

pub fn cloud(number: usize) -> Vec<ReferenceCoordinate> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        2.0 * ((state >> 11) as Scalar / (1_u64 << 53) as Scalar) - 1.0
    };
    (0..number)
        .map(|_| [next(), next(), next()].into())
        .collect()
}

pub fn lattice(side: usize, spacing: Scalar) -> Vec<ReferenceCoordinate> {
    (0..side * side * side)
        .map(|index| {
            [
                (index % side) as Scalar * spacing,
                (index / side % side) as Scalar * spacing,
                (index / (side * side)) as Scalar * spacing,
            ]
            .into()
        })
        .collect()
}
