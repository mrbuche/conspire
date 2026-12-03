use crate::{
    constitutive::solid::hyperelastic::Hyperelastic,
    domain::{
        AtItems, Blocks, ElementModel, ElementModelError, Locate, Minimize, Model,
        NodalCoordinates, ProvidesTangent, SolverFor,
        block::solid::SolidItems,
        boundary::{Conservative, Constrain, Load, NodalState},
        element::solid::{elastic::ElasticElement, hyperelastic::HyperelasticElement},
        solid::{
            NodalForcesSolid, NodalStiffnessesSolidSymmetric,
            elastic::{ElasticElements, ElasticItems},
        },
    },
    math::{
        HessianAccumulate, Quantity, Tensor,
        optimize::{Direct, NewtonRaphson, Optimization, OptimizationError},
    },
    units::Energy,
};
use core::any::type_name;

pub trait HyperelasticElements<const D: usize>
where
    Self: ElasticElements<D>,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, ElementModelError>;
    fn nodal_stiffnesses_symmetric_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_stiffnesses: &mut NodalStiffnessesSolidSymmetric<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_stiffnesses_symmetric(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<NodalStiffnessesSolidSymmetric<D>, ElementModelError> {
        let mut nodal_stiffnesses = NodalStiffnessesSolidSymmetric::zero(nodal_coordinates.len());
        self.nodal_stiffnesses_symmetric_into(nodal_coordinates, &mut nodal_stiffnesses)?;
        Ok(nodal_stiffnesses)
    }
}

impl<B> HyperelasticElements<3> for B
where
    B: SolidItems + ElasticItems<3>,
    B::Model: Hyperelastic,
    B::Item: HyperelasticElement<B::Model>,
    <B::Item as ElasticElement<B::Model>>::Error: Locate,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        (0..self.number_of_items())
            .map(|item| {
                self.with_coordinates(item, nodal_coordinates, |coordinates| {
                    self.item(item)
                        .helmholtz_free_energy(self.model(), coordinates)
                })
            })
            .sum_at_items()
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
    fn nodal_stiffnesses_symmetric_into(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_stiffnesses: &mut NodalStiffnessesSolidSymmetric<3>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let nodes = self.nodes_of(item);
            let stiffnesses = self.stiffnesses_of(item, nodal_coordinates)?;
            nodes.iter().enumerate().for_each(|(local_a, &node_a)| {
                nodes.iter().enumerate().for_each(|(local_b, &node_b)| {
                    if node_a <= node_b {
                        nodal_stiffnesses.accumulate(
                            node_a,
                            node_b,
                            stiffnesses[local_a][local_b].clone(),
                        )
                    }
                })
            });
            Ok(())
        })
    }
}

impl<B, const D: usize> HyperelasticElements<D> for Model<B, D>
where
    B: HyperelasticElements<D>,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        self.blocks.helmholtz_free_energy(nodal_coordinates)
    }
    fn nodal_stiffnesses_symmetric_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_stiffnesses: &mut NodalStiffnessesSolidSymmetric<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_stiffnesses_symmetric_into(nodal_coordinates, nodal_stiffnesses)
    }
}

impl<B1, B2, const D: usize> HyperelasticElements<D> for Blocks<B1, B2>
where
    B1: HyperelasticElements<D>,
    B2: HyperelasticElements<D>,
{
    fn helmholtz_free_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, ElementModelError> {
        Ok(self
            .0
            .helmholtz_free_energy(nodal_coordinates)
            .map_err(|error| error.in_block(0))?
            + self
                .1
                .helmholtz_free_energy(nodal_coordinates)
                .map_err(|error| error.in_block(self.0.number_of_blocks()))?)
    }
    fn nodal_stiffnesses_symmetric_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_stiffnesses: &mut NodalStiffnessesSolidSymmetric<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_symmetric_into(nodal_coordinates, nodal_stiffnesses)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_symmetric_into(nodal_coordinates, nodal_stiffnesses)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
}

impl<B, const D: usize, S> SolverFor<Model<B, D>, Quantity<Energy>, NodalForcesSolid<D>>
    for NewtonRaphson<Direct, S>
where
    B: HyperelasticElements<D>,
{
    type Tangent = NodalStiffnessesSolidSymmetric<D>;
    const SPARSE: bool = true;
}

impl<B, const D: usize> ProvidesTangent<NodalCoordinates<D>, NodalStiffnessesSolidSymmetric<D>>
    for Model<B, D>
where
    B: HyperelasticElements<D>,
{
    fn provide_tangent(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<NodalStiffnessesSolidSymmetric<D>, ElementModelError> {
        self.nodal_stiffnesses_symmetric(nodal_coordinates)
    }
}

impl<B, const D: usize> Minimize<Quantity<Energy>, NodalForcesSolid<D>, NodalCoordinates<D>>
    for Model<B, D>
where
    B: HyperelasticElements<D>,
{
    fn minimize<S>(
        &self,
        boundary_conditions: &impl Constrain<<NodalCoordinates<D> as NodalState>::Layout>,
        applied_loads: &(
             impl Load<NodalCoordinates<D>, NodalForcesSolid<D>>
             + Conservative<NodalCoordinates<D>, Quantity<Energy>>
         ),
        solver: S,
    ) -> Result<NodalCoordinates<D>, OptimizationError>
    where
        S: SolverFor<Self, Quantity<Energy>, NodalForcesSolid<D>>
            + Optimization<Quantity<Energy>, NodalForcesSolid<D>, S::Tangent, NodalCoordinates<D>>,
        Self: ProvidesTangent<NodalCoordinates<D>, S::Tangent>,
    {
        let equality_constraint = boundary_conditions.constraint();
        let sparse = S::SPARSE.then(|| self.sparse_solver(&equality_constraint, D, true));
        solver.minimize(
            |nodal_coordinates: &NodalCoordinates<D>| {
                Ok(self.helmholtz_free_energy(nodal_coordinates)?
                    + applied_loads.potential_energy(nodal_coordinates)?)
            },
            |nodal_coordinates: &NodalCoordinates<D>| {
                let mut nodal_forces = self.nodal_forces(nodal_coordinates)?;
                applied_loads.subtract_from(nodal_coordinates, &mut nodal_forces)?;
                Ok(nodal_forces)
            },
            |nodal_coordinates: &NodalCoordinates<D>| Ok(self.provide_tangent(nodal_coordinates)?),
            self.coordinates().clone().into(),
            equality_constraint,
            sparse,
        )
    }
}
