pub(crate) mod loads;
#[cfg(all(
    test,
    any(
        feature = "cbm",
        feature = "fem",
        feature = "qmm",
        feature = "sph",
        feature = "vem"
    )
))]
mod test;

use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    domain::{
        AtItems, Blocks, ElementModel, ElementModelError, ItemError, Locate, Minimize, Model,
        ProvidesTangent, Root, SolverFor,
        block::{Elements, diffusion::DiffusionItems},
        boundary::{Conservative, Constrain, Load, LoadStiffness, NodalState},
        item::diffusion::DiffusionItem,
    },
    math::{
        Quantity, QuantitySparseVec2D, QuantityVector, Tensor,
        optimize::{Direct, NewtonRaphson, Optimization, OptimizationError, RootFinding},
    },
};
use core::{any::type_name, ops::Index};

pub type NodalFields<L> = QuantityVector<<L as Diffusive>::Field>;
pub type NodalForces<L> = QuantityVector<L>;
pub type NodalStiffnesses<L> = QuantitySparseVec2D<<L as Diffusive>::Stiffness>;

pub trait DiffusionElements<L, const D: usize>
where
    L: Diffusive,
    Self: Elements,
{
    fn potential(
        &self,
        nodal_fields: &NodalFields<L>,
    ) -> Result<Quantity<L::Energy>, ElementModelError>;
    fn nodal_forces_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_forces: &mut NodalForces<L>,
    ) -> Result<(), ElementModelError>;
    fn nodal_forces(
        &self,
        nodal_fields: &NodalFields<L>,
    ) -> Result<NodalForces<L>, ElementModelError> {
        let mut nodal_forces = NodalForces::<L>::zero(nodal_fields.len());
        self.nodal_forces_into(nodal_fields, &mut nodal_forces)?;
        Ok(nodal_forces)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_stiffnesses: &mut NodalStiffnesses<L>,
    ) -> Result<(), ElementModelError>;
    fn nodal_stiffnesses(
        &self,
        nodal_fields: &NodalFields<L>,
    ) -> Result<NodalStiffnesses<L>, ElementModelError> {
        let mut nodal_stiffnesses = NodalStiffnesses::<L>::zero(nodal_fields.len());
        self.nodal_stiffnesses_into(nodal_fields, &mut nodal_stiffnesses)?;
        Ok(nodal_stiffnesses)
    }
}

impl<B, L, const D: usize> DiffusionElements<L, D> for B
where
    L: Diffusive,
    B: DiffusionItems<D>,
    B::Model: Diffusion<D, Balance = L>,
    <B::Item as DiffusionItem<B::Model, D>>::Forces: Index<usize, Output = Quantity<L>>,
    <B::Item as DiffusionItem<B::Model, D>>::Stiffnesses:
        Index<usize, Output: Index<usize, Output = Quantity<L::Stiffness>>>,
    <B::Item as DiffusionItem<B::Model, D>>::Error: Locate,
{
    fn potential(
        &self,
        nodal_fields: &NodalFields<L>,
    ) -> Result<Quantity<L::Energy>, ElementModelError> {
        (0..self.number_of_items())
            .map(|item| {
                self.with_fields(item, nodal_fields, |fields| {
                    self.item(item).potential(self.model(), fields)
                })
            })
            .sum_at_items::<Quantity<L::Energy>>()
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
    fn nodal_forces_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_forces: &mut NodalForces<L>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let forces = self
                .with_fields(item, nodal_fields, |fields| {
                    self.item(item).nodal_forces(self.model(), fields)
                })
                .map_err(|error| {
                    ElementModelError::new(type_name::<Self>(), ItemError::new(item, error))
                })?;
            self.nodes_of(item)
                .iter()
                .enumerate()
                .for_each(|(local, &node)| nodal_forces[node] += forces[local]);
            Ok(())
        })
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_stiffnesses: &mut NodalStiffnesses<L>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let nodes = self.nodes_of(item);
            let stiffnesses = self.stiffnesses_of(item, nodal_fields)?;
            nodes.iter().enumerate().for_each(|(local_a, &node_a)| {
                nodes.iter().enumerate().for_each(|(local_b, &node_b)| {
                    nodal_stiffnesses[node_a][node_b] += stiffnesses[local_a][local_b]
                })
            });
            Ok(())
        })
    }
}

impl<L, B, const D: usize> DiffusionElements<L, D> for Model<B, D>
where
    L: Diffusive,
    B: DiffusionElements<L, D>,
{
    fn potential(
        &self,
        nodal_fields: &NodalFields<L>,
    ) -> Result<Quantity<L::Energy>, ElementModelError> {
        self.blocks.potential(nodal_fields)
    }
    fn nodal_forces_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_forces: &mut NodalForces<L>,
    ) -> Result<(), ElementModelError> {
        self.blocks.nodal_forces_into(nodal_fields, nodal_forces)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_stiffnesses: &mut NodalStiffnesses<L>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_stiffnesses_into(nodal_fields, nodal_stiffnesses)
    }
}

impl<L, B1, B2, const D: usize> DiffusionElements<L, D> for Blocks<B1, B2>
where
    L: Diffusive,
    B1: DiffusionElements<L, D>,
    B2: DiffusionElements<L, D>,
{
    fn potential(
        &self,
        nodal_fields: &NodalFields<L>,
    ) -> Result<Quantity<L::Energy>, ElementModelError> {
        Ok(self
            .0
            .potential(nodal_fields)
            .map_err(|error| error.in_block(0))?
            + self
                .1
                .potential(nodal_fields)
                .map_err(|error| error.in_block(self.0.number_of_blocks()))?)
    }
    fn nodal_forces_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_forces: &mut NodalForces<L>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_forces_into(nodal_fields, nodal_forces)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_forces_into(nodal_fields, nodal_forces)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_fields: &NodalFields<L>,
        nodal_stiffnesses: &mut NodalStiffnesses<L>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_into(nodal_fields, nodal_stiffnesses)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_into(nodal_fields, nodal_stiffnesses)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
}

impl<L, B, const D: usize, S> SolverFor<Model<B, D>, NodalForces<L>, NodalStiffnesses<L>>
    for NewtonRaphson<Direct, S>
where
    L: Diffusive,
    B: DiffusionElements<L, D>,
{
    type Tangent = NodalStiffnesses<L>;
    const SPARSE: bool = true;
}

impl<L, B, const D: usize> Root<NodalForces<L>, NodalStiffnesses<L>, NodalFields<L>> for Model<B, D>
where
    L: Diffusive,
    B: DiffusionElements<L, D>,
{
    fn root<S>(
        &self,
        boundary_conditions: &impl Constrain<<NodalFields<L> as NodalState>::Layout>,
        applied_loads: &(
             impl Load<NodalFields<L>, NodalForces<L>> + LoadStiffness<NodalFields<L>, S::Tangent>
         ),
        solver: S,
    ) -> Result<NodalFields<L>, OptimizationError>
    where
        S: SolverFor<Self, NodalForces<L>, NodalStiffnesses<L>>
            + RootFinding<NodalForces<L>, S::Tangent, NodalFields<L>>,
        Self: ProvidesTangent<NodalFields<L>, S::Tangent>,
    {
        let equality_constraint = boundary_conditions.constraint();
        let sparse = S::SPARSE.then(|| self.sparse_solver(&equality_constraint, 1, true));
        solver.root(
            |nodal_fields| {
                let mut nodal_forces = self.nodal_forces(nodal_fields)?;
                applied_loads.subtract_from(nodal_fields, &mut nodal_forces)?;
                Ok(nodal_forces)
            },
            |nodal_fields| {
                let mut tangent = self.provide_tangent(nodal_fields)?;
                applied_loads.add_stiffness_to(nodal_fields, &mut tangent)?;
                Ok(tangent)
            },
            NodalFields::<L>::zero(self.coordinates().len()),
            equality_constraint,
            sparse,
        )
    }
}

impl<L, B, const D: usize, S> SolverFor<Model<B, D>, Quantity<L::Energy>, NodalForces<L>>
    for NewtonRaphson<Direct, S>
where
    L: Diffusive,
    B: DiffusionElements<L, D>,
{
    type Tangent = NodalStiffnesses<L>;
    const SPARSE: bool = true;
}

impl<L, B, const D: usize> Minimize<Quantity<L::Energy>, NodalForces<L>, NodalFields<L>>
    for Model<B, D>
where
    L: Diffusive,
    B: DiffusionElements<L, D>,
{
    fn minimize<S>(
        &self,
        boundary_conditions: &impl Constrain<<NodalFields<L> as NodalState>::Layout>,
        applied_loads: &(
             impl Load<NodalFields<L>, NodalForces<L>>
             + Conservative<NodalFields<L>, Quantity<L::Energy>>
             + LoadStiffness<NodalFields<L>, S::Tangent>
         ),
        solver: S,
    ) -> Result<NodalFields<L>, OptimizationError>
    where
        S: SolverFor<Self, Quantity<L::Energy>, NodalForces<L>>
            + Optimization<Quantity<L::Energy>, NodalForces<L>, S::Tangent, NodalFields<L>>,
        Self: ProvidesTangent<NodalFields<L>, S::Tangent>,
    {
        let equality_constraint = boundary_conditions.constraint();
        let sparse = S::SPARSE.then(|| self.sparse_solver(&equality_constraint, 1, true));
        solver.minimize(
            |nodal_fields| {
                Ok(self.potential(nodal_fields)? + applied_loads.potential_energy(nodal_fields)?)
            },
            |nodal_fields| {
                let mut nodal_forces = self.nodal_forces(nodal_fields)?;
                applied_loads.subtract_from(nodal_fields, &mut nodal_forces)?;
                Ok(nodal_forces)
            },
            |nodal_fields| {
                let mut tangent = self.provide_tangent(nodal_fields)?;
                applied_loads.add_stiffness_to(nodal_fields, &mut tangent)?;
                Ok(tangent)
            },
            NodalFields::<L>::zero(self.coordinates().len()),
            equality_constraint,
            sparse,
        )
    }
}
