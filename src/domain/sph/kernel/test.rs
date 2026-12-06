use super::Kernel;
use crate::math::{
    Scalar,
    assert::{Assert, AssertionError},
};
use core::f64::consts::PI;

const KERNELS: [Kernel; 2] = [Kernel::WendlandC2, Kernel::CubicSpline];

fn assert_close(a: Scalar, b: Scalar, tolerance: Scalar) -> Result<(), AssertionError> {
    Assert {
        abs_tol: tolerance,
        rel_tol: tolerance,
        ..Default::default()
    }
    .eq_within_tols(a, &b)
}

fn integral(kernel: Kernel) -> Scalar {
    let intervals = 20_000;
    let step = 1.0 / intervals as Scalar;
    let integrand = |q: Scalar| 4.0 * PI * q * q * kernel.shape(q);
    (0..=intervals)
        .map(|index| {
            let weight = match index {
                0 => 1.0,
                _ if index == intervals => 1.0,
                _ if index % 2 == 1 => 4.0,
                _ => 2.0,
            };
            weight * integrand(index as Scalar * step)
        })
        .sum::<Scalar>()
        * step
        / 3.0
}

#[test]
fn the_default_is_the_wendland_kernel() {
    assert!(matches!(Kernel::default(), Kernel::WendlandC2))
}

#[test]
fn the_kernels_are_normalized() -> Result<(), AssertionError> {
    KERNELS
        .iter()
        .try_for_each(|&kernel| assert_close(integral(kernel), 1.0, 1e-9))
}

#[test]
fn the_kernels_have_their_peak_at_the_particle() -> Result<(), AssertionError> {
    assert_close(Kernel::WendlandC2.shape(0.0), 21.0 / (2.0 * PI), 1e-14)?;
    assert_close(Kernel::CubicSpline.shape(0.0), 8.0 / PI, 1e-14)?;
    KERNELS
        .iter()
        .try_for_each(|&kernel| assert_close(kernel.derivative(0.0), 0.0, 1e-14))
}

#[test]
fn the_kernels_vanish_from_the_support_radius_outward() -> Result<(), AssertionError> {
    KERNELS.iter().try_for_each(|&kernel| {
        [1.0, 1.5, 10.0, Scalar::INFINITY]
            .iter()
            .try_for_each(|&q| {
                assert_close(kernel.shape(q), 0.0, 1e-14)?;
                assert_close(kernel.derivative(q), 0.0, 1e-14)
            })
    })
}

#[test]
fn the_kernels_fall_off_smoothly_to_the_support_radius() -> Result<(), AssertionError> {
    KERNELS.iter().try_for_each(|&kernel| {
        let almost = 1.0 - 1e-9;
        assert_close(kernel.shape(almost), 0.0, 1e-9)?;
        assert_close(kernel.derivative(almost), 0.0, 1e-9)
    })
}

#[test]
fn the_kernels_are_positive_and_decrease_with_the_distance() -> Result<(), AssertionError> {
    KERNELS.iter().try_for_each(|&kernel| {
        (0..100).try_for_each(|index| {
            let q = index as Scalar / 100.0;
            Assert::non_negative(&kernel.shape(q))?;
            Assert::non_positive(&kernel.derivative(q))
        })
    })
}

#[test]
fn the_derivative_is_that_of_the_shape() -> Result<(), AssertionError> {
    let step = 1e-6;
    KERNELS.iter().try_for_each(|&kernel| {
        [0.1, 0.3, 0.5, 0.7, 0.9].iter().try_for_each(|&q| {
            let finite_difference =
                (kernel.shape(q + step) - kernel.shape(q - step)) / (2.0 * step);
            assert_close(kernel.derivative(q), finite_difference, 1e-6)
        })
    })
}

#[test]
fn the_cubic_spline_is_continuous_where_its_pieces_meet() -> Result<(), AssertionError> {
    let (below, above) = (0.5 - 1e-12, 0.5 + 1e-12);
    assert_close(
        Kernel::CubicSpline.shape(below),
        Kernel::CubicSpline.shape(above),
        1e-9,
    )?;
    assert_close(
        Kernel::CubicSpline.derivative(below),
        Kernel::CubicSpline.derivative(above),
        1e-9,
    )
}

#[test]
fn the_kernels_have_the_values_of_their_formulas() -> Result<(), AssertionError> {
    assert_close(
        Kernel::WendlandC2.shape(0.5),
        21.0 / (2.0 * PI) * 0.5_f64.powi(4) * 3.0,
        1e-14,
    )?;
    assert_close(
        Kernel::CubicSpline.shape(0.25),
        8.0 / PI * (1.0 - 6.0 * 0.0625 + 6.0 * 0.015625),
        1e-14,
    )?;
    assert_close(
        Kernel::CubicSpline.shape(0.75),
        8.0 / PI * 2.0 * 0.25_f64.powi(3),
        1e-14,
    )
}
