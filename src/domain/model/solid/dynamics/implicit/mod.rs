use super::{Solution, motion::Motion};
use crate::{
    domain::{
        Model, NodalAccelerations, NodalAccelerationsHistory, NodalCoordinates,
        NodalCoordinatesHistory, NodalVelocities, NodalVelocitiesHistory, Stepping,
        boundary::{ConstrainAt, LoadAt, LoadStiffnessAt, Solid},
        solid::{
            NodalForcesSolid, NodalStiffnessesSolid,
            elastic::ElasticElements,
            mass::{InertialMass, InverseMass, MassChoice},
        },
    },
    math::{
        Quantity,
        integrate::{ImplicitDynamics, IntegrationError},
        optimize::RootFinding,
    },
    units::Time,
};

/// The motion of an elastic model with implicit time integration.
pub trait ElasticImplicitDynamics<const D: usize>
where
    Self: Sized,
{
    /// Integrates the motion of the model with an implicit dynamics integrator.
    ///
    /// The masses are those of `mass` ([`Lumped`](crate::domain::lumping::Lumped) or
    /// [`Consistent`](crate::domain::lumping::Consistent)) that the blocks of the model make,
    /// and are added to the sparse tangent.
    /// Fixed degrees of freedom are held like the explicit integration does, and linear
    /// constraints are not supported.
    #[expect(clippy::too_many_arguments)]
    fn integrate<C>(
        &self,
        mass: C,
        integrator: &impl ImplicitDynamics<
            NodalCoordinates<D>,
            NodalForcesSolid<D>,
            NodalStiffnessesSolid<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        solver: impl RootFinding<NodalForcesSolid<D>, NodalStiffnessesSolid<D>, NodalCoordinates<D>>,
        time: &[Quantity<Time>],
        initial_state: (NodalCoordinates<D>, NodalVelocities<D>),
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
        conditions: &impl ConstrainAt<Solid<D>>,
    ) -> Result<Solution<D>, IntegrationError>
    where
        C: MassChoice<Self, D>;
}

impl<B, const D: usize> ElasticImplicitDynamics<D> for Model<B, D>
where
    B: ElasticElements<D>,
{
    fn integrate<C>(
        &self,
        mass: C,
        integrator: &impl ImplicitDynamics<
            NodalCoordinates<D>,
            NodalForcesSolid<D>,
            NodalStiffnessesSolid<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
            NodalAccelerationsHistory<D>,
        >,
        solver: impl RootFinding<NodalForcesSolid<D>, NodalStiffnessesSolid<D>, NodalCoordinates<D>>,
        time: &[Quantity<Time>],
        (mut initial_coordinates, initial_velocities): (NodalCoordinates<D>, NodalVelocities<D>),
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
        conditions: &impl ConstrainAt<Solid<D>>,
    ) -> Result<Solution<D>, IntegrationError>
    where
        C: MassChoice<Self, D>,
    {
        let initial_time = *time
            .first()
            .ok_or(IntegrationError::LengthTimeLessThanTwo)?;
        let masses = mass.masses(self);
        let (inverse, initial_velocities, motion) = Motion::held(
            &masses,
            conditions,
            initial_time,
            &mut initial_coordinates,
            initial_velocities,
            Stepping::Implicit,
        )?;
        let sparse = self.sparse_solver(&motion.constraint_at(initial_time), D, false);
        integrator.integrate(
            |time, coordinates: &NodalCoordinates<D>, _: &NodalVelocities<D>| {
                let mut unbalanced_forces = self
                    .nodal_forces(coordinates)
                    .map_err(|error| error.to_string())?;
                applied_loads.subtract_at(time, coordinates, &mut unbalanced_forces)?;
                Ok(inverse.nodal_accelerations(&unbalanced_forces))
            },
            |time,
             coordinates: &NodalCoordinates<D>,
             _: &NodalVelocities<D>,
             accelerations: &NodalAccelerations<D>| {
                let mut residual = InertialMass::inertial_forces(&masses, accelerations)
                    + self
                        .nodal_forces(coordinates)
                        .map_err(|error| error.to_string())?;
                applied_loads.subtract_at(time, coordinates, &mut residual)?;
                Ok(residual)
            },
            |time, coordinates: &NodalCoordinates<D>, _: &NodalVelocities<D>, dt, beta, _| {
                let mut tangent = self
                    .nodal_stiffnesses(coordinates)
                    .map_err(|error| error.to_string())?;
                let rate = 1.0 / dt;
                masses.add_to_stiffnesses(rate * rate / beta, &mut tangent);
                applied_loads.add_stiffness_at(time, coordinates, &mut tangent)?;
                Ok(tangent)
            },
            solver,
            |time| motion.constraint_at(time),
            Some(sparse),
            time,
            initial_coordinates,
            initial_velocities,
        )
    }
}
