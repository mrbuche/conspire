pub(crate) mod thermoelastic_thermal_conduction;

use crate::{
    domain::{
        NodalCoordinates, NodalVelocities,
        thermal::{NodalTemperatures, capacity::NodalTemperatureRates},
    },
    math::{
        Current, Quantity, Tensor, TensorBlock2x2, TensorRank1, TensorRank2, TensorSparseVec2D,
        TensorTuple, TensorTupleVec, TensorVector,
    },
    units::{
        Force, ForcePerLength, ForcePerTemperature, Length, Power, PowerPerLength,
        PowerPerTemperature, Temperature, TemperatureRate, Velocity,
    },
};
use core::ops::Div;

pub type NodalForceSolidThermal<const D: usize = 3> =
    TensorTuple<TensorRank1<D, Current, Force>, Quantity<Power>>;
pub type NodalForcesSolidThermal<const D: usize = 3> =
    TensorTupleVec<TensorRank1<D, Current, Force>, Quantity<Power>>;
pub type NodalStiffnessSolidThermal<const D: usize = 3> = TensorBlock2x2<
    TensorRank2<D, Current, Current, ForcePerLength>,
    TensorRank1<D, Current, ForcePerTemperature>,
    TensorRank1<D, Current, PowerPerLength>,
    Quantity<PowerPerTemperature>,
>;
pub type NodalStiffnessesSolidThermal<const D: usize = 3> =
    TensorSparseVec2D<NodalStiffnessSolidThermal<D>>;
pub type NodalHeatingSolidThermal<const D: usize = 3> = TensorRank1<D, Current, Force>;
pub type NodalHeatingsSolidThermal<const D: usize = 3> =
    TensorSparseVec2D<NodalHeatingSolidThermal<D>>;
pub type NodalStatesSolidThermal<const D: usize = 3> =
    TensorTupleVec<TensorRank1<D, Current, Length>, Quantity<Temperature>>;
pub type NodalStatesSolidThermalHistory<const D: usize = 3> =
    TensorVector<NodalStatesSolidThermal<D>>;
pub type NodalRatesSolidThermal<const D: usize = 3> =
    TensorTupleVec<TensorRank1<D, Current, Velocity>, Quantity<TemperatureRate>>;
pub type NodalRatesSolidThermalHistory<const D: usize = 3> =
    TensorVector<NodalRatesSolidThermal<D>>;

pub(crate) fn split_states<const D: usize>(
    states: &NodalStatesSolidThermal<D>,
) -> (NodalCoordinates<D>, NodalTemperatures) {
    (
        states.iter().map(|state| state.0.clone()).collect(),
        states.iter().map(|state| state.1).collect(),
    )
}

pub(crate) fn join_states<const D: usize>(
    coordinates: &NodalCoordinates<D>,
    temperatures: &NodalTemperatures,
) -> NodalStatesSolidThermal<D> {
    coordinates
        .iter()
        .zip(temperatures.iter())
        .map(|(coordinate, &temperature)| TensorTuple(coordinate.clone(), temperature))
        .collect()
}

pub(crate) fn split_rates<const D: usize>(
    rates: &NodalRatesSolidThermal<D>,
) -> (NodalVelocities<D>, NodalTemperatureRates) {
    (
        rates.iter().map(|rate| rate.0.clone()).collect(),
        rates.iter().map(|rate| rate.1).collect(),
    )
}

pub(crate) fn join_rates<const D: usize>(
    velocities: NodalVelocities<D>,
    temperature_rates: NodalTemperatureRates,
) -> NodalRatesSolidThermal<D> {
    velocities
        .into_iter()
        .zip(temperature_rates)
        .map(|(velocity, rate)| TensorTuple(velocity, rate))
        .collect()
}

impl<const D: usize> Div<NodalStiffnessesSolidThermal<D>> for &NodalForcesSolidThermal<D> {
    type Output = NodalStatesSolidThermal<D>;
    fn div(self, _nodal_stiffnesses: NodalStiffnessesSolidThermal<D>) -> Self::Output {
        unimplemented!(
            "A mesh-scale step wants the sparse solver the caller supplies, which a division has nowhere to hold."
        )
    }
}
