use crate::{
    constitutive::solid::hyperelastic_viscoplastic::HyperelasticViscoplastic,
    domain::{
        AtItems, Blocks, ElasticViscoplasticAndElastic, ElementModel, ElementModelError, Locate,
        Model, NodalCoordinates, NodalCoordinatesHistory,
        block::solid::{SolidItems, viscoplastic::ViscoplasticStateVariables},
        boundary::{ConservativeAt, ConstrainAt, LoadAt, LoadStiffnessAt, NodalState},
        item::solid::{
            elastic_viscoplastic::ElasticViscoplasticItem,
            hyperelastic_viscoplastic::HyperelasticViscoplasticItem,
        },
        solid::{
            NodalForcesSolid, NodalStiffnessesSolid,
            elastic_viscoplastic::{ElasticViscoplasticDaeElements, ElasticViscoplasticElements},
            hyperelastic::HyperelasticElements,
        },
    },
    math::{
        Derivative, Differentiable, Quantity, Scalar, Tensor, TensorTuple, TensorVec, TensorVector,
        integrate::{
            ButcherTableau, EmbeddedTableau, Integrable, IntegrationError,
            integrate_rkmk_dae_adaptive_minimize, rkmk_dae_step_minimize,
        },
        optimize::{EqualityConstraint, Optimization},
    },
    mechanics::Times,
    units::{Energy, Time},
};
use core::{any::type_name, ops::Mul};

pub trait HyperelasticViscoplasticElements<S, const D: usize>
where
    Self: ElasticViscoplasticElements<S, D>,
    S: Differentiable,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Quantity<Energy>, ElementModelError>;
}

impl<B, const G: usize, const D: usize, Y>
    HyperelasticViscoplasticElements<ViscoplasticStateVariables<G, Y>, D> for B
where
    B: SolidItems<D> + ElasticViscoplasticElements<ViscoplasticStateVariables<G, Y>, D>,
    B::Model: HyperelasticViscoplastic<Y>,
    B::Item: HyperelasticViscoplasticItem<B::Model, G, Y>,
    Y: Differentiable + Tensor,
    <B::Item as ElasticViscoplasticItem<B::Model, G, Y>>::Error: Locate,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        (0..self.number_of_items())
            .map(|item| {
                self.with_coordinates(item, nodal_coordinates, |coordinates| {
                    self.item(item).helmholtz_free_energy(
                        self.model(),
                        coordinates,
                        &state_variables[item],
                    )
                })
            })
            .sum_at_items()
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
}

impl<B, S, const D: usize> HyperelasticViscoplasticElements<S, D> for Model<B, D>
where
    B: HyperelasticViscoplasticElements<S, D>,
    S: Differentiable,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        self.blocks
            .helmholtz_free_energy(nodal_coordinates, state_variables)
    }
}

impl<B1, B2, S, const D: usize> HyperelasticViscoplasticElements<S, D>
    for ElasticViscoplasticAndElastic<B1, B2>
where
    B1: HyperelasticViscoplasticElements<S, D>,
    B2: HyperelasticElements<D>,
    S: Differentiable,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        Ok(self
            .0
            .helmholtz_free_energy(nodal_coordinates, state_variables)?
            + self
                .1
                .helmholtz_free_energy(nodal_coordinates)
                .map_err(|error| error.in_block(self.0.number_of_blocks()))?)
    }
}

impl<B1, B2, S1, S2, const D: usize> HyperelasticViscoplasticElements<TensorTuple<S1, S2>, D>
    for Blocks<B1, B2>
where
    B1: HyperelasticViscoplasticElements<S1, D>,
    B2: HyperelasticViscoplasticElements<S2, D>,
    S1: Differentiable + Tensor,
    S2: Differentiable + Tensor,
    Derivative<S1>: Tensor,
    Derivative<S2>: Tensor,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &TensorTuple<S1, S2>,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        Ok(self
            .0
            .helmholtz_free_energy(nodal_coordinates, &state_variables.0)?
            + self
                .1
                .helmholtz_free_energy(nodal_coordinates, &state_variables.1)?)
    }
}

/// The minimize-based sibling of
/// [`crate::domain::solid::elastic_viscoplastic::RootRkmkDae`]: `F` (here,
/// nodal equilibrium) is resolved by potential minimization at every RK stage
/// abscissa from every Gauss point's stage-consistent plastic state, for
/// models whose equilibrium is naturally posed that way rather than as a
/// stress residual. One blanket impl over any [`Model`] whose blocks are
/// [`ElasticViscoplasticDaeElements`] (the topology/flatten/unflatten/rate
/// machinery, shared with the root-finding sibling since the field shape
/// doesn't care how a stage is solved) and [`HyperelasticViscoplasticElements`]
/// (for the potential itself) — a single [`Block`](crate::fem::block::Block),
/// nested [`Blocks`] to any depth, or an [`ElasticViscoplasticAndElastic`]
/// pairing.
pub trait RootRkmkDaeMinimize<const D: usize, Y = Quantity> {
    /// The model's plastic-state history type.
    type History;
    /// Solve under an applied load, resolving nodal equilibrium by potential
    /// minimization at every RK stage of every load-step window while every
    /// Gauss point's plastic state advances on its group.
    fn root_rkmk_dae_minimize<Tab: ButcherTableau>(
        &self,
        solver: impl Optimization<
            Quantity<Energy>,
            NodalForcesSolid<D>,
            NodalStiffnessesSolid<D>,
            NodalCoordinates<D>,
        >,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + ConservativeAt<NodalCoordinates<D>, Quantity<Energy>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError>;
    /// As [`Self::root_rkmk_dae_minimize`], but the whole span is stepped
    /// under embedded (`Tab::D`) error control rather than on the supplied
    /// load grid.
    ///
    /// Two times in `time` give only the span, and the controller's own
    /// accepted steps are reported. More than two are requested report
    /// times — the convention of the flat DAE loop — and every Gauss point's
    /// plastic state is served at each from the geodesic `HermiteSegment` of
    /// the accepted step containing it, so nodal equilibrium is then
    /// re-solved (by minimization) there.
    fn root_rkmk_dae_adaptive_minimize<Tab: EmbeddedTableau>(
        &self,
        solver: impl Optimization<
            Quantity<Energy>,
            NodalForcesSolid<D>,
            NodalStiffnessesSolid<D>,
            NodalCoordinates<D>,
        >,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + ConservativeAt<NodalCoordinates<D>, Quantity<Energy>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
        abs_tol: Scalar,
        rel_tol: Scalar,
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError>;
}

impl<B, Y, const D: usize> RootRkmkDaeMinimize<D, Y> for Model<B, D>
where
    B: ElasticViscoplasticDaeElements<Y, D> + HyperelasticViscoplasticElements<B::State, D>,
    <B::Field as Integrable>::Point: Clone,
    <B::Field as Integrable>::Increment: Clone + Differentiable<Time>,
    for<'a> &'a Derivative<<B::Field as Integrable>::Increment, Time>:
        Mul<Quantity<Time>, Output = <B::Field as Integrable>::Increment>,
    Derivative<<B::Field as Integrable>::Increment, Time>:
        Mul<Quantity<Time>, Output = <B::Field as Integrable>::Increment>,
    B::State: Clone,
    B::History: TensorVec<Item = B::State>,
{
    type History = B::History;
    #[allow(clippy::type_complexity)]
    fn root_rkmk_dae_minimize<Tab: ButcherTableau>(
        &self,
        solver: impl Optimization<
            Quantity<Energy>,
            NodalForcesSolid<D>,
            NodalStiffnessesSolid<D>,
            NodalCoordinates<D>,
        >,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + ConservativeAt<NodalCoordinates<D>, Quantity<Energy>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError> {
        let blocks = self.blocks();
        let reference: NodalCoordinates<D> = self.coordinates().clone().into();
        let at = |t: Quantity<Time>| {
            EqualityConstraint::from_reference(bcs.constraint_at(t), &reference)
        };
        let sparse = self.sparse_solver(&at(time[0]), D, true);
        let function = |time: Quantity<Time>,
                        state: &<B::Field as Integrable>::Point,
                        nodal_coordinates: &NodalCoordinates<D>|
         -> Result<Quantity<Energy>, String> {
            Ok(
                blocks.helmholtz_free_energy(nodal_coordinates, &B::unflatten(state))?
                    + applied_loads.potential_energy_at(time, nodal_coordinates)?,
            )
        };
        let jacobian = |time: Quantity<Time>,
                        state: &<B::Field as Integrable>::Point,
                        nodal_coordinates: &NodalCoordinates<D>|
         -> Result<NodalForcesSolid<D>, String> {
            let mut nodal_forces = blocks.nodal_forces(nodal_coordinates, &B::unflatten(state))?;
            applied_loads.subtract_at(time, nodal_coordinates, &mut nodal_forces)?;
            Ok(nodal_forces)
        };
        let hessian = |time: Quantity<Time>,
                       state: &<B::Field as Integrable>::Point,
                       nodal_coordinates: &NodalCoordinates<D>|
         -> Result<NodalStiffnessesSolid<D>, String> {
            let mut nodal_stiffnesses =
                blocks.nodal_stiffnesses(nodal_coordinates, &B::unflatten(state))?;
            applied_loads.add_stiffness_at(time, nodal_coordinates, &mut nodal_stiffnesses)?;
            Ok(nodal_stiffnesses)
        };
        let rate =
            |t: Quantity<Time>,
             state: &<B::Field as Integrable>::Point,
             nodal_coordinates: &NodalCoordinates<D>|
             -> Result<Derivative<<B::Field as Integrable>::Increment, Time>, String> {
                Ok(blocks.dae_rate(t, nodal_coordinates, state)?)
            };
        let equality_constraint = at;
        let mut state = B::flatten(&ElasticViscoplasticElements::initial_state(blocks));
        let guess: NodalCoordinates<D> = self.coordinates().clone().into();
        let mut nodal_coordinates = solver
            .minimize(
                |x| function(time[0], &state, x),
                |x| jacobian(time[0], &state, x),
                |x| hessian(time[0], &state, x),
                guess,
                equality_constraint(time[0]),
                Some(sparse.clone()),
            )
            .map_err(|error| IntegrationError::from(format!("{error:?}")))?;
        let mut times = Times::new();
        let mut nodal_coordinates_history = NodalCoordinatesHistory::new();
        let mut state_variables_history = Self::History::new();
        let mut scratch = Vec::new();
        let mut carry = None;
        times.push(time[0]);
        nodal_coordinates_history.push(nodal_coordinates.clone());
        state_variables_history.push(B::unflatten(&state));
        for step in time.windows(2) {
            let advanced = rkmk_dae_step_minimize::<
                B::Field,
                Tab,
                Quantity<Energy>,
                NodalForcesSolid<D>,
                NodalStiffnessesSolid<D>,
                NodalCoordinates<D>,
                Time,
            >(
                &mut |t, state, nodal_coordinates| rate(t, state, nodal_coordinates),
                function,
                jacobian,
                hessian,
                &solver,
                &state,
                &nodal_coordinates,
                step[0],
                step[1] - step[0],
                &mut scratch,
                carry.as_ref(),
                equality_constraint,
                Some(sparse.clone()),
            )
            .map_err(|error| IntegrationError::from(format!("{error:?}")))?;
            state = advanced.0;
            nodal_coordinates = advanced.1;
            carry = advanced.2;
            times.push(step[1]);
            nodal_coordinates_history.push(nodal_coordinates.clone());
            state_variables_history.push(B::unflatten(&state));
        }
        Ok((times, nodal_coordinates_history, state_variables_history))
    }
    #[allow(clippy::type_complexity)]
    fn root_rkmk_dae_adaptive_minimize<Tab: EmbeddedTableau>(
        &self,
        solver: impl Optimization<
            Quantity<Energy>,
            NodalForcesSolid<D>,
            NodalStiffnessesSolid<D>,
            NodalCoordinates<D>,
        >,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + ConservativeAt<NodalCoordinates<D>, Quantity<Energy>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
        abs_tol: Scalar,
        rel_tol: Scalar,
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError> {
        let blocks = self.blocks();
        let reference: NodalCoordinates<D> = self.coordinates().clone().into();
        let at = |t: Quantity<Time>| {
            EqualityConstraint::from_reference(bcs.constraint_at(t), &reference)
        };
        let sparse = self.sparse_solver(&at(time[0]), D, true);
        let function = |time: Quantity<Time>,
                        state: &<B::Field as Integrable>::Point,
                        nodal_coordinates: &NodalCoordinates<D>|
         -> Result<Quantity<Energy>, String> {
            Ok(
                blocks.helmholtz_free_energy(nodal_coordinates, &B::unflatten(state))?
                    + applied_loads.potential_energy_at(time, nodal_coordinates)?,
            )
        };
        let jacobian = |time: Quantity<Time>,
                        state: &<B::Field as Integrable>::Point,
                        nodal_coordinates: &NodalCoordinates<D>|
         -> Result<NodalForcesSolid<D>, String> {
            let mut nodal_forces = blocks.nodal_forces(nodal_coordinates, &B::unflatten(state))?;
            applied_loads.subtract_at(time, nodal_coordinates, &mut nodal_forces)?;
            Ok(nodal_forces)
        };
        let hessian = |time: Quantity<Time>,
                       state: &<B::Field as Integrable>::Point,
                       nodal_coordinates: &NodalCoordinates<D>|
         -> Result<NodalStiffnessesSolid<D>, String> {
            let mut nodal_stiffnesses =
                blocks.nodal_stiffnesses(nodal_coordinates, &B::unflatten(state))?;
            applied_loads.add_stiffness_at(time, nodal_coordinates, &mut nodal_stiffnesses)?;
            Ok(nodal_stiffnesses)
        };
        let rate =
            |t: Quantity<Time>,
             state: &<B::Field as Integrable>::Point,
             nodal_coordinates: &NodalCoordinates<D>|
             -> Result<Derivative<<B::Field as Integrable>::Increment, Time>, String> {
                Ok(blocks.dae_rate(t, nodal_coordinates, state)?)
            };
        let equality_constraint = at;
        let state = B::flatten(&ElasticViscoplasticElements::initial_state(blocks));
        let guess: NodalCoordinates<D> = self.coordinates().clone().into();
        let nodal_coordinates = solver
            .minimize(
                |x| function(time[0], &state, x),
                |x| jacobian(time[0], &state, x),
                |x| hessian(time[0], &state, x),
                guess,
                equality_constraint(time[0]),
                Some(sparse.clone()),
            )
            .map_err(|error| IntegrationError::from(format!("{error:?}")))?;
        let (times, state_points_history, nodal_coordinates_history) =
            integrate_rkmk_dae_adaptive_minimize::<
                B::Field,
                Tab,
                Quantity<Energy>,
                NodalForcesSolid<D>,
                NodalStiffnessesSolid<D>,
                NodalCoordinates<D>,
                TensorVector<<B::Field as Integrable>::Point>,
                NodalCoordinatesHistory<D>,
                Time,
            >(
                |t, state, nodal_coordinates| rate(t, state, nodal_coordinates),
                function,
                jacobian,
                hessian,
                &solver,
                time,
                (state, nodal_coordinates),
                abs_tol,
                rel_tol,
                equality_constraint,
                Some(sparse),
            )
            .map_err(|error| IntegrationError::from(format!("{error:?}")))?;
        let state_variables_history = state_points_history.iter().map(B::unflatten).collect();
        Ok((times, nodal_coordinates_history, state_variables_history))
    }
}
