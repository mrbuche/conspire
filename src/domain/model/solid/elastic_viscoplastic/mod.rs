use crate::{
    constitutive::{
        fluid::viscoplastic::Viscoplastic, solid::elastic_viscoplastic::ElasticViscoplastic,
    },
    domain::{
        AtItems, Blocks, ElasticViscoplasticAndElastic, ElementModel, ElementModelError, ItemError,
        Locate, Model, NodalCoordinates, NodalCoordinatesHistory,
        block::{
            Elements,
            solid::{
                SolidItems,
                viscoplastic::{ViscoplasticEvolution, ViscoplasticStateVariables},
            },
        },
        boundary::{ConstrainAt, LoadAt, LoadStiffnessAt, NodalState},
        item::solid::elastic_viscoplastic::ElasticViscoplasticItem,
        solid::{NodalForcesSolid, NodalStiffnessesSolid, elastic::ElasticElements},
    },
    math::{
        Current, Derivative, Differentiable, Quantity, Scalar, Tensor, TensorRank1, TensorRank2,
        TensorTuple, TensorTupleVec, TensorVec, TensorVector,
        integrate::{
            ButcherTableau, EmbeddedTableau, Integrable, IntegrationError, Product,
            integrate_rkmk_dae_adaptive_root, rkmk_dae_step_root,
        },
        optimize::{EqualityConstraint, RootFinding},
    },
    mechanics::Times,
    units::{Force, ForcePerLength, Time},
};
use core::{
    any::type_name,
    array::from_fn,
    ops::{Index, Mul},
};

type NodalForce<const D: usize> = TensorRank1<D, Current, Force>;
type NodalStiffness<const D: usize> = TensorRank2<D, Current, Current, ForcePerLength>;

pub trait ElasticViscoplasticElements<S, const D: usize>
where
    Self: Elements,
    S: Differentiable,
{
    fn initial_state(&self) -> S;
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_forces(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<NodalForcesSolid<D>, ElementModelError> {
        let mut nodal_forces = NodalForcesSolid::zero(nodal_coordinates.len());
        self.nodal_forces_into(nodal_coordinates, state_variables, &mut nodal_forces)?;
        Ok(nodal_forces)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_stiffnesses(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<NodalStiffnessesSolid<D>, ElementModelError> {
        let mut nodal_stiffnesses = NodalStiffnessesSolid::zero(nodal_coordinates.len());
        self.nodal_stiffnesses_into(nodal_coordinates, state_variables, &mut nodal_stiffnesses)?;
        Ok(nodal_stiffnesses)
    }
    fn state_variables_evolution(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Derivative<S>, ElementModelError>;
}

impl<B, const G: usize, const D: usize, Y>
    ElasticViscoplasticElements<ViscoplasticStateVariables<G, Y>, D> for B
where
    B: SolidItems<D>,
    B::Model: ElasticViscoplastic<Y>,
    B::Item: ElasticViscoplasticItem<B::Model, G, Y>,
    Y: Differentiable + Tensor,
    <B::Item as ElasticViscoplasticItem<B::Model, G, Y>>::Forces:
        Index<usize, Output = NodalForce<D>>,
    <B::Item as ElasticViscoplasticItem<B::Model, G, Y>>::Stiffnesses:
        Index<usize, Output: Index<usize, Output = NodalStiffness<D>>>,
    <B::Item as ElasticViscoplasticItem<B::Model, G, Y>>::Error: Locate,
{
    fn initial_state(&self) -> ViscoplasticStateVariables<G, Y> {
        (0..self.number_of_items())
            .map(|_| from_fn(|_| <B::Model as Viscoplastic<Y>>::initial_state(self.model())).into())
            .collect()
    }
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let forces = self
                .with_coordinates(item, nodal_coordinates, |coordinates| {
                    self.item(item)
                        .nodal_forces(self.model(), coordinates, &state_variables[item])
                })
                .map_err(|error| {
                    ElementModelError::new(type_name::<Self>(), ItemError::new(item, error))
                })?;
            self.nodes_of(item)
                .iter()
                .enumerate()
                .for_each(|(local, &node)| nodal_forces[node] += &forces[local]);
            Ok(())
        })
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let nodes = self.nodes_of(item);
            let stiffnesses = self
                .with_coordinates(item, nodal_coordinates, |coordinates| {
                    self.item(item).nodal_stiffnesses(
                        self.model(),
                        coordinates,
                        &state_variables[item],
                    )
                })
                .map_err(|error| {
                    ElementModelError::new(type_name::<Self>(), ItemError::new(item, error))
                })?;
            nodes.iter().enumerate().for_each(|(local_a, &node_a)| {
                nodes.iter().enumerate().for_each(|(local_b, &node_b)| {
                    nodal_stiffnesses[node_a][node_b] += &stiffnesses[local_a][local_b]
                })
            });
            Ok(())
        })
    }
    fn state_variables_evolution(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &ViscoplasticStateVariables<G, Y>,
    ) -> Result<ViscoplasticEvolution<G, Y>, ElementModelError> {
        (0..self.number_of_items())
            .map(|item| {
                self.with_coordinates(item, nodal_coordinates, |coordinates| {
                    self.item(item).state_variables_evolution(
                        self.model(),
                        coordinates,
                        &state_variables[item],
                    )
                })
            })
            .collect_at_items()
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
}

impl<B, S, const D: usize> ElasticViscoplasticElements<S, D> for Model<B, D>
where
    B: ElasticViscoplasticElements<S, D>,
    S: Differentiable,
{
    fn initial_state(&self) -> S {
        self.blocks.initial_state()
    }
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_forces_into(nodal_coordinates, state_variables, nodal_forces)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_stiffnesses_into(nodal_coordinates, state_variables, nodal_stiffnesses)
    }
    fn state_variables_evolution(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Derivative<S>, ElementModelError> {
        self.blocks
            .state_variables_evolution(nodal_coordinates, state_variables)
    }
}

impl<B1, B2, S, const D: usize> ElasticViscoplasticElements<S, D>
    for ElasticViscoplasticAndElastic<B1, B2>
where
    B1: ElasticViscoplasticElements<S, D>,
    B2: ElasticElements<D>,
    S: Differentiable,
{
    fn initial_state(&self) -> S {
        self.0.initial_state()
    }
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_forces_into(nodal_coordinates, state_variables, nodal_forces)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_forces_into(nodal_coordinates, nodal_forces)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_into(nodal_coordinates, state_variables, nodal_stiffnesses)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_into(nodal_coordinates, nodal_stiffnesses)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn state_variables_evolution(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &S,
    ) -> Result<Derivative<S>, ElementModelError> {
        self.0
            .state_variables_evolution(nodal_coordinates, state_variables)
            .map_err(|error| error.in_block(0))
    }
}

impl<B1, B2, S1, S2, const D: usize> ElasticViscoplasticElements<TensorTuple<S1, S2>, D>
    for Blocks<B1, B2>
where
    B1: ElasticViscoplasticElements<S1, D>,
    B2: ElasticViscoplasticElements<S2, D>,
    S1: Differentiable + Tensor,
    S2: Differentiable + Tensor,
    Derivative<S1>: Tensor,
    Derivative<S2>: Tensor,
{
    fn initial_state(&self) -> TensorTuple<S1, S2> {
        (self.0.initial_state(), self.1.initial_state()).into()
    }
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &TensorTuple<S1, S2>,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_forces_into(nodal_coordinates, &state_variables.0, nodal_forces)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_forces_into(nodal_coordinates, &state_variables.1, nodal_forces)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &TensorTuple<S1, S2>,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_into(nodal_coordinates, &state_variables.0, nodal_stiffnesses)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_into(nodal_coordinates, &state_variables.1, nodal_stiffnesses)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn state_variables_evolution(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        state_variables: &TensorTuple<S1, S2>,
    ) -> Result<Derivative<TensorTuple<S1, S2>>, ElementModelError> {
        Ok((
            self.0
                .state_variables_evolution(nodal_coordinates, &state_variables.0)
                .map_err(|error| error.in_block(0))?,
            self.1
                .state_variables_evolution(nodal_coordinates, &state_variables.1)
                .map_err(|error| error.in_block(self.0.number_of_blocks()))?,
        )
            .into())
    }
}

/// The RKMK-DAE stage-equilibrium step, mirroring the constitutive-level
/// `RootRkmkDae`: `F` (here, nodal equilibrium) is resolved at every RK stage
/// abscissa from every Gauss point's stage-consistent plastic state, rather
/// than frozen across the load-step window — so the coupling is the tableau's
/// own order instead of first order, at the cost of `Tab::STAGES` equilibrium
/// solves per window instead of one. One blanket impl over any [`Model`] whose
/// blocks are [`ElasticViscoplasticDaeElements`] — a single block, nested
/// [`Blocks`] to any depth, or an [`ElasticViscoplasticAndElastic`] pairing.
pub trait RootRkmkDae<const D: usize, Y = Quantity> {
    /// The model's plastic-state history type.
    type History;
    /// Solve under an applied load, resolving nodal equilibrium at every RK
    /// stage of every load-step window while every Gauss point's plastic
    /// state advances on its group.
    fn root_rkmk_dae<Tab: ButcherTableau>(
        &self,
        solver: impl RootFinding<NodalForcesSolid<D>, NodalStiffnessesSolid<D>, NodalCoordinates<D>>,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError>;
    /// As [`Self::root_rkmk_dae`], but the whole span is stepped under
    /// embedded (`Tab::D`) error control rather than on the supplied load
    /// grid.
    ///
    /// Two times in `time` give only the span, and the controller's own
    /// accepted steps are reported. More than two are requested report
    /// times — the convention of the flat DAE loop — and every Gauss point's
    /// plastic state is served at each from the geodesic `HermiteSegment` of
    /// the accepted step containing it, so nodal equilibrium is then
    /// re-solved there.
    fn root_rkmk_dae_adaptive<Tab: EmbeddedTableau>(
        &self,
        solver: impl RootFinding<NodalForcesSolid<D>, NodalStiffnessesSolid<D>, NodalCoordinates<D>>,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
        abs_tol: Scalar,
        rel_tol: Scalar,
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError>;
}

/// Per-topology machinery behind [`RootRkmkDae`]: the whole-mesh
/// [`Integrable`] every Gauss point's plastic state lives on (a
/// per-Gauss-point [`List`](crate::math::integrate::List) for one block,
/// a [`Product`] of those for [`Blocks`]), how to flatten/unflatten between
/// it and the block's native per-element [`State`](Self::State), and how to
/// evaluate every Gauss point's plastic rate at a stage's nodal coordinates.
/// Composes recursively over nested [`Blocks`] and forwards over
/// [`ElasticViscoplasticAndElastic`], the same way
/// [`ElasticViscoplasticElements`] does.
pub trait ElasticViscoplasticDaeElements<Y, const D: usize>
where
    Self: Elements,
{
    /// The whole-mesh field this topology's plastic state lives on.
    type Field: Integrable<Increment: Differentiable<Time>>;
    /// The per-element grouped state — a per-Gauss-point list for one block,
    /// a [`TensorTuple`] of those for [`Blocks`].
    type State: Clone + Differentiable + Tensor;
    /// Time history of [`Self::State`].
    type History: TensorVec<Item = Self::State>;
    /// Flattens [`Self::State`] into [`Self::Field`]'s `Point`.
    fn flatten(state: &Self::State) -> <Self::Field as Integrable>::Point;
    /// The inverse of [`Self::flatten`].
    fn unflatten(flat: &<Self::Field as Integrable>::Point) -> Self::State;
    /// Evaluates every Gauss point's plastic rate at `nodal_coordinates`.
    fn dae_rate(
        &self,
        t: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        flat: &<Self::Field as Integrable>::Point,
    ) -> Result<Derivative<<Self::Field as Integrable>::Increment, Time>, ElementModelError>;
}

impl<B1, B2, Y, const D: usize> ElasticViscoplasticDaeElements<Y, D> for Blocks<B1, B2>
where
    B1: ElasticViscoplasticDaeElements<Y, D>,
    B2: ElasticViscoplasticDaeElements<Y, D>,
    TensorTuple<<B1::Field as Integrable>::Point, <B2::Field as Integrable>::Point>: Tensor<
        Unit = (
            <<B1::Field as Integrable>::Point as Tensor>::Unit,
            <<B2::Field as Integrable>::Point as Tensor>::Unit,
        ),
    >,
    TensorTuple<<B1::Field as Integrable>::Increment, <B2::Field as Integrable>::Increment>: Tensor<
        Unit = (
            <<B1::Field as Integrable>::Increment as Tensor>::Unit,
            <<B2::Field as Integrable>::Increment as Tensor>::Unit,
        ),
    >,
    TensorTuple<B1::State, B2::State>: Clone + Differentiable + Tensor,
    Derivative<B1::State>: Tensor,
    Derivative<B2::State>: Tensor,
    TensorTupleVec<B1::State, B2::State>: TensorVec<Item = TensorTuple<B1::State, B2::State>>,
{
    type Field = Product<B1::Field, B2::Field>;
    type State = TensorTuple<B1::State, B2::State>;
    type History = TensorTupleVec<B1::State, B2::State>;
    fn flatten(state: &Self::State) -> <Self::Field as Integrable>::Point {
        TensorTuple(B1::flatten(&state.0), B2::flatten(&state.1))
    }
    fn unflatten(flat: &<Self::Field as Integrable>::Point) -> Self::State {
        TensorTuple(B1::unflatten(&flat.0), B2::unflatten(&flat.1))
    }
    fn dae_rate(
        &self,
        t: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        flat: &<Self::Field as Integrable>::Point,
    ) -> Result<Derivative<<Self::Field as Integrable>::Increment, Time>, ElementModelError> {
        Ok((
            self.0
                .dae_rate(t, nodal_coordinates, &flat.0)
                .map_err(|error| error.in_block(0))?,
            self.1
                .dae_rate(t, nodal_coordinates, &flat.1)
                .map_err(|error| error.in_block(self.0.number_of_blocks()))?,
        )
            .into())
    }
}

impl<B1, B2, Y, const D: usize> ElasticViscoplasticDaeElements<Y, D>
    for ElasticViscoplasticAndElastic<B1, B2>
where
    B1: ElasticViscoplasticDaeElements<Y, D>,
    B2: ElasticElements<D>,
{
    type Field = B1::Field;
    type State = B1::State;
    type History = B1::History;
    fn flatten(state: &Self::State) -> <Self::Field as Integrable>::Point {
        B1::flatten(state)
    }
    fn unflatten(flat: &<Self::Field as Integrable>::Point) -> Self::State {
        B1::unflatten(flat)
    }
    fn dae_rate(
        &self,
        t: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        flat: &<Self::Field as Integrable>::Point,
    ) -> Result<Derivative<<Self::Field as Integrable>::Increment, Time>, ElementModelError> {
        self.0
            .dae_rate(t, nodal_coordinates, flat)
            .map_err(|error| error.in_block(0))
    }
}

impl<B, Y, const D: usize> RootRkmkDae<D, Y> for Model<B, D>
where
    B: ElasticViscoplasticDaeElements<Y, D> + ElasticViscoplasticElements<B::State, D>,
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
    fn root_rkmk_dae<Tab: ButcherTableau>(
        &self,
        solver: impl RootFinding<NodalForcesSolid<D>, NodalStiffnessesSolid<D>, NodalCoordinates<D>>,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError> {
        let blocks = self.blocks();
        let reference = NodalCoordinates::from(self.coordinates().clone());
        let at = |t: Quantity<Time>| {
            EqualityConstraint::from_reference(bcs.constraint_at(t), &reference)
        };
        let sparse = self.sparse_solver(&at(time[0]), D, false);
        let function = |time: Quantity<Time>,
                        state: &<B::Field as Integrable>::Point,
                        nodal_coordinates: &NodalCoordinates<D>|
         -> Result<NodalForcesSolid<D>, String> {
            let mut nodal_forces = blocks.nodal_forces(nodal_coordinates, &B::unflatten(state))?;
            applied_loads.subtract_at(time, nodal_coordinates, &mut nodal_forces)?;
            Ok(nodal_forces)
        };
        let jacobian = |time: Quantity<Time>,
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
            .root(
                |x: &NodalCoordinates<D>| function(time[0], &state, x),
                |x: &NodalCoordinates<D>| jacobian(time[0], &state, x),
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
            let advanced = rkmk_dae_step_root::<
                B::Field,
                Tab,
                NodalForcesSolid<D>,
                NodalStiffnessesSolid<D>,
                NodalCoordinates<D>,
                Time,
            >(
                &mut |t, state, nodal_coordinates| rate(t, state, nodal_coordinates),
                function,
                jacobian,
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
    fn root_rkmk_dae_adaptive<Tab: EmbeddedTableau>(
        &self,
        solver: impl RootFinding<NodalForcesSolid<D>, NodalStiffnessesSolid<D>, NodalCoordinates<D>>,
        time: &[Quantity<Time>],
        bcs: &impl ConstrainAt<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
         ),
        abs_tol: Scalar,
        rel_tol: Scalar,
    ) -> Result<(Times, NodalCoordinatesHistory<D>, Self::History), IntegrationError> {
        let blocks = self.blocks();
        let reference = NodalCoordinates::from(self.coordinates().clone());
        let at = |t: Quantity<Time>| {
            EqualityConstraint::from_reference(bcs.constraint_at(t), &reference)
        };
        let sparse = self.sparse_solver(&at(time[0]), D, false);
        let function = |time: Quantity<Time>,
                        state: &<B::Field as Integrable>::Point,
                        nodal_coordinates: &NodalCoordinates<D>|
         -> Result<NodalForcesSolid<D>, String> {
            let mut nodal_forces = blocks.nodal_forces(nodal_coordinates, &B::unflatten(state))?;
            applied_loads.subtract_at(time, nodal_coordinates, &mut nodal_forces)?;
            Ok(nodal_forces)
        };
        let jacobian = |time: Quantity<Time>,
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
        let guess = NodalCoordinates::from(self.coordinates().clone());
        let nodal_coordinates = solver
            .root(
                |x: &NodalCoordinates<D>| function(time[0], &state, x),
                |x: &NodalCoordinates<D>| jacobian(time[0], &state, x),
                guess,
                equality_constraint(time[0]),
                Some(sparse.clone()),
            )
            .map_err(|error| IntegrationError::from(format!("{error:?}")))?;
        let (times, state_points_history, nodal_coordinates_history) =
            integrate_rkmk_dae_adaptive_root::<
                B::Field,
                Tab,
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
