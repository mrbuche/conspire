use super::{Solution, ThermoelasticThermalConductionDynamics, held};
use crate::{
    domain::{
        Model, NodalAccelerationsHistory, NodalCoordinates, NodalCoordinatesHistory,
        NodalVelocities, NodalVelocitiesHistory, Stepping,
        boundary::{ConstrainAt, LoadAt, LoadStiffnessAt, SolidThermal},
        multiphysics::solid_thermal::{
            NodalForcesSolidThermal, NodalStatesSolidThermal, NodalStiffnessesSolidThermal,
            join_states, split_states,
            thermoelastic_thermal_conduction::rates::{
                ThermoelasticThermalConductionRateElements, add_capacities, add_heatings,
            },
        },
        solid::{
            NodalStiffnessesSolid,
            mass::{InertialMass, MassChoice},
        },
        thermal::{
            NodalTemperatures,
            capacity::{CapacityChoice, InertialHeatCapacity},
            transient::{NodalTemperatureRatesHistory, NodalTemperaturesHistory},
        },
    },
    math::{
        Quantity, Tensor, TensorTuple,
        integrate::{ImplicitDynamicsCoupled, IntegrationError},
        optimize::RootFinding,
    },
    units::Time,
};

/// The motion and temperatures of a thermoelastic model that conducts heat, with implicit time
/// integration.
pub trait ThermoelasticThermalConductionImplicitDynamics<const D: usize = 3>
where
    Self: Sized,
{
    /// Integrates the motion and temperatures of the model with an implicit coupled integrator.
    ///
    /// The masses are those of `mass` ([`Lumped`](crate::domain::lumping::Lumped) or
    /// [`Consistent`](crate::domain::lumping::Consistent)) that the blocks of the model make,
    /// and the heat capacities those of `capacity`, in the same way.
    /// Both are added to the sparse tangent, which is the exact derivative of the residual. Fixed degrees of freedom, whose
    /// indices are `(D + 1) * node + component` with the temperature as the last component, are held at
    /// their initial values, and linear constraints are not supported.
    #[expect(clippy::too_many_arguments)]
    fn integrate<C, K>(
        &self,
        mass: C,
        capacity: K,
        integrator: &impl ImplicitDynamicsCoupled<
            NodalCoordinates<D>,
            NodalTemperatures,
            NodalStatesSolidThermal<D>,
            NodalForcesSolidThermal<D>,
            NodalStiffnessesSolidThermal<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
            NodalTemperaturesHistory,
            NodalTemperatureRatesHistory,
        >,
        solver: impl RootFinding<
            NodalForcesSolidThermal<D>,
            NodalStiffnessesSolidThermal<D>,
            NodalStatesSolidThermal<D>,
        >,
        time: &[Quantity<Time>],
        initial_state: (NodalCoordinates<D>, NodalVelocities<D>),
        initial_temperatures: NodalTemperatures,
        applied_loads: &(
             impl LoadAt<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
             + LoadStiffnessAt<NodalStatesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
         ),
        conditions: &impl ConstrainAt<SolidThermal<D>>,
    ) -> Result<Solution<D>, IntegrationError>
    where
        C: MassChoice<Self, D>,
        K: CapacityChoice<Self>;
}

impl<B, const D: usize> ThermoelasticThermalConductionImplicitDynamics<D> for Model<B, D>
where
    B: ThermoelasticThermalConductionRateElements<D>,
{
    fn integrate<C, K>(
        &self,
        mass: C,
        capacity: K,
        integrator: &impl ImplicitDynamicsCoupled<
            NodalCoordinates<D>,
            NodalTemperatures,
            NodalStatesSolidThermal<D>,
            NodalForcesSolidThermal<D>,
            NodalStiffnessesSolidThermal<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
            NodalTemperaturesHistory,
            NodalTemperatureRatesHistory,
        >,
        solver: impl RootFinding<
            NodalForcesSolidThermal<D>,
            NodalStiffnessesSolidThermal<D>,
            NodalStatesSolidThermal<D>,
        >,
        time: &[Quantity<Time>],
        (mut initial_coordinates, initial_velocities): (NodalCoordinates<D>, NodalVelocities<D>),
        mut initial_temperatures: NodalTemperatures,
        applied_loads: &(
             impl LoadAt<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
             + LoadStiffnessAt<NodalStatesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
         ),
        conditions: &impl ConstrainAt<SolidThermal<D>>,
    ) -> Result<Solution<D>, IntegrationError>
    where
        C: MassChoice<Self, D>,
        K: CapacityChoice<Self>,
    {
        let initial_time = *time
            .first()
            .ok_or(IntegrationError::LengthTimeLessThanTwo)?;
        let masses = mass.masses(self);
        let capacities = capacity.capacities(self);
        let (inverse_masses, inverse_capacities, initial_velocities, motion) = held(
            &masses,
            &capacities,
            conditions,
            initial_time,
            &mut initial_coordinates,
            &mut initial_temperatures,
            initial_velocities,
            "implicit thermoelastic-thermal dynamics",
            Stepping::Implicit,
        )?;
        let sparse = self.sparse_solver(&motion.constraint_at(initial_time), D + 1, false);
        integrator.integrate_coupled(
            |time, coordinates, velocities, temperatures| {
                self.nodal_rates(
                    coordinates,
                    velocities,
                    temperatures,
                    time,
                    applied_loads,
                    &inverse_masses,
                    &inverse_capacities,
                )
                .map_err(|error| error.to_string())
            },
            |time, coordinates, velocities, accelerations, temperatures, rates| {
                let mut internal = self
                    .nodal_forces(coordinates, velocities, temperatures)
                    .map_err(|error| error.to_string())?;
                applied_loads.subtract_at(
                    time,
                    &join_states(coordinates, temperatures),
                    &mut internal,
                )?;
                let inertial_forces = InertialMass::inertial_forces(&masses, accelerations);
                let capacitive_heating = capacities.capacitive_heating(rates);
                Ok(internal
                    .into_iter()
                    .zip(inertial_forces)
                    .zip(capacitive_heating)
                    .map(|((internal, inertial_force), capacitive)| {
                        TensorTuple(inertial_force + internal.0, capacitive + internal.1)
                    })
                    .collect())
            },
            |time, coordinates, velocities, temperatures, dt, beta, gamma| {
                let (mut tangent, heatings) = self
                    .nodal_stiffnesses(coordinates, velocities, temperatures)
                    .map_err(|error| error.to_string())?;
                let rate = 1.0 / dt;
                add_heatings(&mut tangent, &heatings, rate * (gamma / beta));
                let mut inertial = NodalStiffnessesSolid::zero(coordinates.len());
                masses.add_to_stiffnesses(rate * rate / beta, &mut inertial);
                inertial.iter().enumerate().for_each(|(a, row)| {
                    row.entries().for_each(|(b, stiffness)| {
                        tangent[a][b] += TensorTuple(
                            TensorTuple(stiffness.clone(), Default::default()),
                            TensorTuple(Default::default(), Default::default()),
                        )
                    })
                });
                add_capacities(&mut tangent, &capacities, rate);
                applied_loads.add_stiffness_at(
                    time,
                    &join_states(coordinates, temperatures),
                    &mut tangent,
                )?;
                Ok(tangent)
            },
            join_states,
            split_states,
            solver,
            |time| motion.constraint_at(time),
            Some(sparse),
            time,
            initial_coordinates,
            initial_velocities,
            initial_temperatures,
        )
    }
}
