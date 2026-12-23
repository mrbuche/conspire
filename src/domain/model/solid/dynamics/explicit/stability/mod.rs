//! Whether a run of explicit dynamics checks that its time step is stable.

#[cfg(all(test, feature = "cbm"))]
mod test;

use crate::domain::{lumping::Lumped, solid::mass::MassChoice};

use crate::domain::stability::{Checked, Estimates, Unchecked};

use crate::{
    domain::{
        Model, NodalAccelerations, NodalAccelerationsHistory, NodalCoordinates,
        NodalCoordinatesHistory, NodalVelocities, NodalVelocitiesHistory,
        solid::{dynamics::Solution, mass::LumpedMassElements, time_scale::TimeScaleElements},
        time_scale::time_scale_from_eigenvalue,
    },
    math::{
        Quantity,
        integrate::{ExplicitDynamics, IntegrationError},
    },
    units::{Mass, RateSquared, Time},
};

/// The time scale of a motion whose largest rate squared is that of a time scale and more.
///
/// The largest eigenvalue of a sum of stiffnesses is no larger than the sum of theirs.
fn with_added_rate(time_scale: Quantity<Time>, added: Quantity<RateSquared>) -> Quantity<Time> {
    if added > Quantity::default() {
        let seconds = time_scale.value();
        time_scale_from_eigenvalue(Quantity::new(1.0 / (seconds * seconds)) + added)
    } else {
        time_scale
    }
}

/// Whether a run of explicit dynamics checks that its time step is stable, for a choice of
/// masses, which a policy that checks may not support.
pub trait Stability<M, C, const D: usize>
where
    C: MassChoice<M, D>,
{
    /// Takes the steps, with the accelerations from `function`, and `held` gives the coordinates
    /// as the motion that holds some of them has them. The loads give the rate squared that
    /// they add to that of the model, from its lumped masses.
    #[expect(clippy::too_many_arguments)]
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
        load_rate: impl Fn(&[Quantity<Mass>]) -> Quantity<RateSquared>,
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
        _: impl Fn(&[Quantity<Mass>]) -> Quantity<RateSquared>,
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
        load_rate: impl Fn(&[Quantity<Mass>]) -> Quantity<RateSquared>,
    ) -> Result<Solution<D>, IntegrationError> {
        let Self { safety, interval } = self;
        let added = load_rate(model.nodal_lumped_masses().as_slice());
        let (initial_coordinates, initial_velocities) = initial_state;
        let mut estimates = Estimates::new(interval)?;
        integrator.integrate_bounded(
            function,
            |time, coordinates, _| {
                estimates.at_evaluation(|| {
                    model
                        .fastest_time_scale(&model.coordinates, &held(time, coordinates))
                        .map(|time_scale| with_added_rate(time_scale, added))
                        .map_err(|error| error.to_string())
                })
            },
            safety,
            time,
            initial_coordinates,
            initial_velocities,
        )
    }
}
