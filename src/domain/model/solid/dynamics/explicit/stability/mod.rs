//! Whether a run of explicit dynamics checks that its time step is stable.

#[cfg(all(test, feature = "cbm"))]
mod test;

use crate::domain::{lumping::Lumped, solid::mass::MassChoice};

use crate::domain::stability::{Checked, Unchecked};

use crate::{
    domain::{
        Model, NodalAccelerations, NodalAccelerationsHistory, NodalCoordinates,
        NodalCoordinatesHistory, NodalVelocities, NodalVelocitiesHistory,
        solid::{dynamics::Solution, mass::LumpedMassElements, time_scale::TimeScaleElements},
    },
    math::{
        Quantity, Scalar,
        integrate::{ExplicitDynamics, IntegrationError},
    },
    units::Time,
};

/// Whether a run of explicit dynamics checks that its time step is stable, for a choice of
/// masses, which a policy that checks may not support.
pub trait Stability<M, C, const D: usize>
where
    C: MassChoice<M, D>,
{
    /// Takes the steps, with the accelerations from `function`, and `held` gives the coordinates
    /// as the motion that holds some of them has them.
    fn integrate(
        self,
        model: &M,
        held: impl Fn(Quantity<Time>, &NodalCoordinates<D>) -> NodalCoordinates<D>,
        integrator: &impl ExplicitDynamics<
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        function: impl FnMut(
            Quantity<Time>,
            &NodalCoordinates<D>,
            &NodalVelocities<D>,
        ) -> Result<NodalAccelerations<D>, String>,
        time: &[Quantity<Time>],
        initial_state: (NodalCoordinates<D>, NodalVelocities<D>),
    ) -> Result<Solution<D>, IntegrationError>;
}

impl<M, C, const D: usize> Stability<M, C, D> for Unchecked
where
    C: MassChoice<M, D>,
{
    fn integrate(
        self,
        _: &M,
        _: impl Fn(Quantity<Time>, &NodalCoordinates<D>) -> NodalCoordinates<D>,
        integrator: &impl ExplicitDynamics<
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        function: impl FnMut(
            Quantity<Time>,
            &NodalCoordinates<D>,
            &NodalVelocities<D>,
        ) -> Result<NodalAccelerations<D>, String>,
        time: &[Quantity<Time>],
        initial_state: (NodalCoordinates<D>, NodalVelocities<D>),
    ) -> Result<Solution<D>, IntegrationError> {
        let (initial_coordinates, initial_velocities) = initial_state;
        integrator.integrate(function, time, initial_coordinates, initial_velocities)
    }
}

impl<B, const D: usize> Stability<Model<B, D>, Lumped, D> for Checked
where
    B: LumpedMassElements<D> + TimeScaleElements<D>,
{
    fn integrate(
        self,
        model: &Model<B, D>,
        held: impl Fn(Quantity<Time>, &NodalCoordinates<D>) -> NodalCoordinates<D>,
        integrator: &impl ExplicitDynamics<
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        function: impl FnMut(
            Quantity<Time>,
            &NodalCoordinates<D>,
            &NodalVelocities<D>,
        ) -> Result<NodalAccelerations<D>, String>,
        time: &[Quantity<Time>],
        initial_state: (NodalCoordinates<D>, NodalVelocities<D>),
    ) -> Result<Solution<D>, IntegrationError> {
        let Self { safety, interval } = self;
        let (initial_coordinates, initial_velocities) = initial_state;
        if interval == 0 {
            return Err(IntegrationError::Intermediate(
                "The interval between estimates of the time scale must be at least one."
                    .to_string(),
            ));
        }
        let mut evaluations = 0;
        let mut time_scale = Time::seconds(Scalar::INFINITY);
        integrator.integrate_bounded(
            function,
            |time, coordinates: &NodalCoordinates<D>, _: &NodalVelocities<D>| {
                if evaluations % interval == 0 {
                    time_scale = model
                        .fastest_time_scale(&model.coordinates, &held(time, coordinates))
                        .map_err(|error| error.to_string())?;
                }
                evaluations += 1;
                Ok(time_scale)
            },
            safety,
            time,
            initial_coordinates,
            initial_velocities,
        )
    }
}
