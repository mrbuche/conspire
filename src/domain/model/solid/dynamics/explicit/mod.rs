use super::{Solution, motion::Motion};
use crate::{
    domain::{
        ElementModelError, Model, NodalAccelerations, NodalAccelerationsHistory, NodalCoordinates,
        NodalCoordinatesHistory, NodalVelocities, NodalVelocitiesHistory, Stepping,
        boundary::{ConstrainAt, LoadAt, Solid},
        solid::{
            NodalForcesSolid,
            elastic::{ElasticElements, ParallelElasticElements},
            mass::{InverseMass, MassChoice},
        },
    },
    math::{
        Quantity,
        integrate::{ExplicitDynamics, IntegrationError},
    },
    units::Time,
};

mod execution;
mod stability;

pub use execution::Execution;
pub use stability::Stability;

/// The motion of an elastic model with explicit time integration.
pub trait ElasticExplicitDynamics<const D: usize>
where
    Self: Sized,
{
    fn nodal_accelerations(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        time: Quantity<Time>,
        applied_loads: &impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>,
        masses: &impl InverseMass<D>,
    ) -> Result<NodalAccelerations<D>, ElementModelError>;
    /// Integrates the motion of the model with an explicit dynamics integrator.
    ///
    /// The masses are those of `mass` ([`Lumped`](crate::domain::lumping::Lumped) or [`Consistent`](crate::domain::lumping::Consistent)) that the blocks of the model
    /// make, and `stability` ([`Unchecked`](crate::domain::stability::Unchecked) or [`Checked`](crate::domain::stability::Checked)) says whether the time step is checked
    /// against the stability limit, which a policy may only do for some choices of masses. Fixed
    /// degrees of freedom, whose indices are `D * node + component`, are held by giving them no
    /// velocity, and no acceleration from the inverse of the masses. Linear constraints are not
    /// supported. The nodal forces are computed as `execution` says, with identical results
    /// either way.
    #[expect(clippy::too_many_arguments)]
    fn integrate<C>(
        &self,
        execution: Execution,
        stability: impl Stability<Self, C, D>,
        mass: C,
        integrator: &impl ExplicitDynamics<
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        time: &[Quantity<Time>],
        initial_state: (NodalCoordinates<D>, NodalVelocities<D>),
        applied_loads: &impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>,
        conditions: &impl ConstrainAt<Solid<D>>,
    ) -> Result<Solution<D>, IntegrationError>
    where
        C: MassChoice<Self, D>;
}

impl<B, const D: usize> ElasticExplicitDynamics<D> for Model<B, D>
where
    B: ParallelElasticElements<D>,
{
    fn nodal_accelerations(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        time: Quantity<Time>,
        applied_loads: &impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>,
        masses: &impl InverseMass<D>,
    ) -> Result<NodalAccelerations<D>, ElementModelError> {
        let mut unbalanced_forces = self.nodal_forces(nodal_coordinates)?;
        applied_loads
            .subtract_at(time, nodal_coordinates, &mut unbalanced_forces)
            .map_err(|error| ElementModelError::new("the applied loads", error))?;
        Ok(masses.nodal_accelerations(&unbalanced_forces))
    }
    fn integrate<C>(
        &self,
        execution: Execution,
        stability: impl Stability<Self, C, D>,
        mass: C,
        integrator: &impl ExplicitDynamics<
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        time: &[Quantity<Time>],
        (mut initial_coordinates, initial_velocities): (NodalCoordinates<D>, NodalVelocities<D>),
        applied_loads: &impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>,
        conditions: &impl ConstrainAt<Solid<D>>,
    ) -> Result<Solution<D>, IntegrationError>
    where
        C: MassChoice<Self, D>,
    {
        let initial_time = *time
            .first()
            .ok_or(IntegrationError::LengthTimeLessThanTwo)?;
        let masses = mass.masses(self);
        let (masses, initial_velocities, motion) = Motion::held(
            &masses,
            conditions,
            initial_time,
            &mut initial_coordinates,
            initial_velocities,
            Stepping::Explicit,
        )?;
        let mut run = execution.start(self)?;
        let (times, mut coordinates, velocities, accelerations) = stability.integrate(
            self,
            |time, coordinates| {
                let mut coordinates = coordinates.clone();
                motion.apply(time, &mut coordinates);
                coordinates
            },
            integrator,
            |time, coordinates, _| {
                let mut coordinates = coordinates.clone();
                motion.apply(time, &mut coordinates);
                self.nodal_accelerations_in(&mut run, &coordinates, time, applied_loads, &masses)
                    .map_err(|error| error.to_string())
            },
            time,
            (initial_coordinates, initial_velocities),
            |lumped_masses| applied_loads.largest_squared_rate(lumped_masses),
        )?;
        motion.record(&times, &mut coordinates);
        Ok((times, coordinates, velocities, accelerations))
    }
}
