#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod boundary;
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod chemical;
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod density;
#[cfg(all(feature = "gpu", feature = "elements"))]
mod device;
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod diffusion;
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod electrical;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod factor;
pub(crate) mod from;
pub(crate) mod lumping;
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod multiphysics;
pub(crate) mod parallel;
pub(crate) mod solid;
pub(crate) mod stability;
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod thermal;
#[cfg_attr(
    not(any(feature = "fem", feature = "vem", feature = "cbm")),
    allow(dead_code)
)]
pub(crate) mod volume;

#[cfg(all(feature = "gpu", feature = "fem"))]
pub use device::{DeviceError, Resident};

#[cfg(feature = "gpu")]
use crate::gpu::Device;
use crate::{
    domain::{
        ElementModelError,
        block::{element::Elements, finalize_node_neighbors, solver_from_neighbors},
        boundary::{Conservative, Constrain, Load, LoadStiffness, NodalState},
    },
    geometry::{
        Coordinates,
        mesh::{NodeSets, SideSets},
    },
    math::{
        Current, Execution, Reference, Tensor, TensorRank1Vec, TensorRank1Vec2D,
        optimize::{EqualityConstraint, Optimization, OptimizationError, RootFinding},
        sparse::SparseSolver,
    },
    units::{Acceleration, Length, Velocity},
};
use core::{any::Any, fmt::Debug};
use std::sync::Mutex;

pub(crate) fn nodal_coordinates<const D: usize>(
    coordinates: Coordinates<D>,
) -> NodalReferenceCoordinates<D> {
    coordinates
        .into_iter()
        .map(|coordinate| coordinate.with_unit())
        .collect()
}

/// How a scheme steps through time.
///
/// An explicit scheme has no solve, so it imposes the degrees of freedom that are held
/// itself, and an implicit one gives them to the solve of its step, which may hold them by
/// multipliers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Stepping {
    Explicit,
    Implicit,
}

pub type NodalCoordinates<const D: usize> = TensorRank1Vec<D, Current, Length>;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub type NodalCoordinatesHistory<const D: usize> = TensorRank1Vec2D<D, Current, Length>;
pub type NodalReferenceCoordinates<const D: usize> = TensorRank1Vec<D, Reference, Length>;
pub type NodalAccelerations<const D: usize> = TensorRank1Vec<D, Current, Acceleration>;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub type NodalAccelerationsHistory<const D: usize> = TensorRank1Vec2D<D, Current, Acceleration>;
pub type NodalVelocities<const D: usize> = TensorRank1Vec<D, Current, Velocity>;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub type NodalVelocitiesHistory<const D: usize> = TensorRank1Vec2D<D, Current, Velocity>;

#[derive(Debug)]
pub struct Model<B, const D: usize> {
    pub(crate) blocks: B,
    pub(crate) coordinates: NodalReferenceCoordinates<D>,
    pub(crate) node_sets: NodeSets,
    pub(crate) side_sets: SideSets,
    pub(crate) execution: Execution,
    pub(crate) assembly: Assembly,
    #[cfg(feature = "gpu")]
    pub(crate) device: Option<Device>,
}

pub(crate) type Assembly = Mutex<Option<Box<dyn Any + Send>>>;

impl<B, const D: usize> Model<B, D> {
    /// The sets of nodes the model took from its mesh.
    pub fn node_sets(&self) -> &NodeSets {
        &self.node_sets
    }
    /// The sets of element sides the model took from its mesh.
    pub fn side_sets(&self) -> &SideSets {
        &self.side_sets
    }
}

#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
#[derive(Debug)]
pub struct Blocks<B1, B2>(pub B1, pub B2);

#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
#[derive(Debug)]
pub struct ElasticViscoplasticAndElastic<B1, B2>(pub(crate) B1, pub(crate) B2);

pub trait ElementModel<const D: usize>
where
    Self: Debug,
{
    fn coordinates(&self) -> &NodalReferenceCoordinates<D>;
}

impl<B, const D: usize> Elements for Model<B, D>
where
    B: Elements,
{
    fn node_neighbors(&self, neighbors: &mut [Vec<usize>]) {
        self.blocks.node_neighbors(neighbors)
    }
    fn number_of_blocks(&self) -> usize {
        self.blocks.number_of_blocks()
    }
}

impl<B1, B2> Elements for Blocks<B1, B2>
where
    B1: Elements,
    B2: Elements,
{
    fn node_neighbors(&self, neighbors: &mut [Vec<usize>]) {
        self.0.node_neighbors(neighbors);
        self.1.node_neighbors(neighbors)
    }
    fn number_of_blocks(&self) -> usize {
        self.0.number_of_blocks() + self.1.number_of_blocks()
    }
}

impl<B1, B2> Elements for ElasticViscoplasticAndElastic<B1, B2>
where
    B1: Elements,
    B2: Elements,
{
    fn node_neighbors(&self, neighbors: &mut [Vec<usize>]) {
        self.0.node_neighbors(neighbors);
        self.1.node_neighbors(neighbors)
    }
    fn number_of_blocks(&self) -> usize {
        self.0.number_of_blocks() + self.1.number_of_blocks()
    }
}

impl<B, const D: usize> Model<B, D> {
    pub fn blocks(&self) -> &B {
        &self.blocks
    }
}

impl<B, const D: usize> Model<B, D> {
    /// The same model, with the work of its Newton solves done as the execution says: the nodal
    /// stiffnesses of an elastic root are assembled on that many threads, with the same values to
    /// the bit as on one.
    pub fn with_execution(mut self, execution: Execution) -> Self {
        self.execution = execution;
        self.assembly = Assembly::default();
        self
    }
    /// The execution of the work of the Newton solves.
    pub fn execution(&self) -> Execution {
        self.execution
    }
}

#[cfg(feature = "gpu")]
impl<B, const D: usize> Model<B, D> {
    /// The same model, solving its linear systems on a device, by cuDSS, where it has a sparse
    /// direct solver, and with the execution of [`with_execution`](Self::with_execution), which
    /// also computes the values of each matrix on the host.
    ///
    /// The device is first asked at the first solve, so that a device or a library that is not
    /// there is the error of that solve.
    pub fn with_device(mut self, device: &Device, execution: Execution) -> Self {
        self.device = Some(device.clone());
        self.with_execution(execution)
    }
    /// The device the linear systems are solved on, if there is one.
    pub fn device(&self) -> Option<&Device> {
        self.device.as_ref()
    }
}

#[cfg_attr(
    not(any(feature = "fem", feature = "vem", feature = "cbm")),
    allow(dead_code)
)]
impl<B, const D: usize> Model<B, D>
where
    B: Elements,
{
    /// The nodes that share an element with each node, sorted and without repeats.
    pub(crate) fn finalized_neighbors(&self) -> Vec<Vec<usize>> {
        let mut neighbors = vec![Vec::new(); self.coordinates.len()];
        self.node_neighbors(&mut neighbors);
        finalize_node_neighbors(&mut neighbors);
        neighbors
    }
    /// The sparse solver for the nodes that share an element, with `dimension` unknowns for each
    /// node.
    pub(crate) fn sparse_solver(
        &self,
        equality_constraints: &[EqualityConstraint],
        dimension: usize,
        symmetric: bool,
    ) -> SparseSolver {
        let solver = solver_from_neighbors(
            &self.finalized_neighbors(),
            equality_constraints,
            dimension,
            symmetric,
        );
        #[cfg(feature = "gpu")]
        if let Some(device) = &self.device {
            return solver.on_device(device, self.execution);
        }
        solver
    }
}

impl<B, const D: usize> ElementModel<D> for Model<B, D>
where
    B: Debug,
{
    fn coordinates(&self) -> &NodalReferenceCoordinates<D> {
        &self.coordinates
    }
}

#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub trait Root<F, J, X>
where
    Self: Sized,
    X: NodalState,
{
    fn root<S>(
        &self,
        boundary_conditions: &impl Constrain<X::Layout>,
        applied_loads: &(impl Load<X, F> + LoadStiffness<X, S::Tangent>),
        solver: S,
    ) -> Result<X, OptimizationError>
    where
        S: SolverFor<Self, F, J> + RootFinding<F, S::Tangent, X>,
        Self: ProvidesTangent<X, S::Tangent>;
}

#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub trait Minimize<F, J, X>
where
    Self: Sized,
    X: NodalState,
{
    fn minimize<S>(
        &self,
        boundary_conditions: &impl Constrain<X::Layout>,
        applied_loads: &(impl Load<X, J> + Conservative<X, F>),
        solver: S,
    ) -> Result<X, OptimizationError>
    where
        S: SolverFor<Self, F, J> + Optimization<F, J, S::Tangent, X>,
        Self: ProvidesTangent<X, S::Tangent>;
}

impl<B, const D: usize> From<(B, NodalReferenceCoordinates<D>)> for Model<B, D> {
    fn from((blocks, coordinates): (B, NodalReferenceCoordinates<D>)) -> Self {
        Self {
            blocks,
            coordinates,
            node_sets: NodeSets::new(),
            side_sets: SideSets::new(),
            execution: Execution::Serial,
            assembly: Assembly::default(),
            #[cfg(feature = "gpu")]
            device: None,
        }
    }
}

/// A solver that can minimize a model, and the tangent it works from.
///
/// The family of the model, being carried by the energy and force types,
/// keeps the implementations for one solver from overlapping.
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub trait SolverFor<M, F, J> {
    type Tangent;
    /// Whether the solver wants the sparse structure of the assembled tangent.
    const SPARSE: bool;
}

/// A model that can hand out its tangent in the form a solver asks for.
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub trait ProvidesTangent<X, T> {
    fn provide_tangent(&self, argument: &X) -> Result<T, ElementModelError>;
}
