use super::{super::test::THERMAL_CONDUCTIVITY, Fourier, TemperatureGradient};
use crate::constitutive::thermal::conduction::ThermalConduction;
use crate::math::assert::Assert;
use crate::{
    math::{Scalar, Tensor},
    mechanics::test::get_temperature_gradient,
};

#[test]
fn size() {
    assert_eq!(
        core::mem::size_of::<Fourier>(),
        core::mem::size_of::<Scalar>()
    )
}

#[test]
fn thermal_conductivity() -> Result<(), crate::math::assert::AssertionError> {
    let model = Fourier {
        thermal_conductivity: THERMAL_CONDUCTIVITY,
    };
    model
        .heat_flux(&get_temperature_gradient())?
        .iter()
        .zip((get_temperature_gradient() * -model.thermal_conductivity()).iter())
        .try_for_each(|(heat_flux_i, entry_i)| Assert::eq(heat_flux_i, entry_i))
}

#[test]
fn zero() -> Result<(), crate::math::assert::AssertionError> {
    Fourier {
        thermal_conductivity: THERMAL_CONDUCTIVITY,
    }
    .heat_flux(&TemperatureGradient::from([0.0, 0.0, 0.0]))?
    .iter()
    .try_for_each(Assert::zero)
}

mod plane {
    use super::*;

    #[test]
    fn the_flux_and_the_tangent_are_those_of_a_scalar_in_two_dimensions()
    -> Result<(), crate::math::assert::AssertionError> {
        use crate::{
            constitutive::diffusion::Diffusion,
            math::{Tensor, assert::Assert},
        };
        let model = Fourier {
            thermal_conductivity: THERMAL_CONDUCTIVITY,
        };
        let gradient = TemperatureGradient::<2>::from([3.0, -4.0]);
        let scalar = model.thermal_conductivity;
        Diffusion::<2>::flux(&model, &gradient)?
            .iter()
            .zip((gradient.clone() * -scalar).iter())
            .try_for_each(|(flux_i, entry_i)| Assert::eq(flux_i, entry_i))?;
        Diffusion::<2>::tangent(&model, &gradient)?
            .iter()
            .enumerate()
            .try_for_each(|(i, row)| {
                row.iter().enumerate().try_for_each(|(j, entry)| {
                    let expected = if i == j {
                        -scalar
                    } else {
                        crate::math::Quantity::default()
                    };
                    Assert::default().eq_within_tols(entry, &expected)
                })
            })
    }
}
