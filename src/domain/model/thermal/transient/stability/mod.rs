//! Whether a run of explicit thermal integration checks that its time step is stable.

#[cfg(all(test, feature = "cbm"))]
mod test;

use super::{NodalTemperatureRatesHistory, NodalTemperaturesHistory, Solution};
use crate::{
    domain::{
        Model,
        lumping::Lumped,
        stability::{Checked, Estimates, Unchecked},
        thermal::{
            NodalTemperatures,
            capacity::{CapacityChoice, LumpedHeatCapacityElements, NodalTemperatureRates},
            time_scale::ThermalTimeScaleElements,
        },
    },
    math::{
        Quantity,
        integrate::{Explicit, IntegrationError, Spectrum},
    },
    units::Time,
};

/// Whether a run of explicit thermal integration checks that its time step is stable, for a
/// choice of heat capacities, which a policy that checks may not support.
pub trait Stability<M, C>
where
    C: CapacityChoice<M>,
{
    /// Takes the steps, with the rates of the temperatures from `function`, and `held` gives the
    /// temperatures as the motion that holds some of them has them.
    fn integrate(
        self,
        model: &M,
        held: impl Fn(Quantity<Time>, &NodalTemperatures) -> NodalTemperatures,
        integrator: &impl Explicit<
            NodalTemperatures,
            NodalTemperaturesHistory,
            NodalTemperatureRatesHistory,
        >,
        function: impl FnMut(
            Quantity<Time>,
            &NodalTemperatures,
        ) -> Result<NodalTemperatureRates, String>,
        time: &[Quantity<Time>],
        initial_temperatures: NodalTemperatures,
    ) -> Result<Solution, IntegrationError>;
}

impl<M, C> Stability<M, C> for Unchecked
where
    C: CapacityChoice<M>,
{
    fn integrate(
        self,
        _: &M,
        _: impl Fn(Quantity<Time>, &NodalTemperatures) -> NodalTemperatures,
        integrator: &impl Explicit<
            NodalTemperatures,
            NodalTemperaturesHistory,
            NodalTemperatureRatesHistory,
        >,
        function: impl FnMut(
            Quantity<Time>,
            &NodalTemperatures,
        ) -> Result<NodalTemperatureRates, String>,
        time: &[Quantity<Time>],
        initial_temperatures: NodalTemperatures,
    ) -> Result<Solution, IntegrationError> {
        integrator.integrate(function, time, initial_temperatures)
    }
}

impl<B, const D: usize> Stability<Model<B, D>, Lumped> for Checked
where
    B: LumpedHeatCapacityElements<D>,
    Model<B, D>: ThermalTimeScaleElements<D>,
{
    fn integrate(
        self,
        model: &Model<B, D>,
        held: impl Fn(Quantity<Time>, &NodalTemperatures) -> NodalTemperatures,
        integrator: &impl Explicit<
            NodalTemperatures,
            NodalTemperaturesHistory,
            NodalTemperatureRatesHistory,
        >,
        function: impl FnMut(
            Quantity<Time>,
            &NodalTemperatures,
        ) -> Result<NodalTemperatureRates, String>,
        time: &[Quantity<Time>],
        initial_temperatures: NodalTemperatures,
    ) -> Result<Solution, IntegrationError> {
        let Self { safety, interval } = self;
        let mut estimates = Estimates::new(interval)?;
        integrator.integrate_bounded(
            function,
            |time, temperatures| {
                let time_scale = estimates.at_evaluation(|| {
                    model
                        .fastest_diffusive_time_scale(&model.coordinates, &held(time, temperatures))
                        .map_err(|error| error.to_string())
                })?;
                Ok(Spectrum::Real(time_scale))
            },
            safety,
            time,
            initial_temperatures,
        )
    }
}
