use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    domain::{
        Blocks, ElementModel, ElementModelError, ItemError, Locate, Model, NodalCoordinates,
        NodalCoordinatesHistory, NodalVelocities, NodalVelocitiesHistory,
        block::{Elements, solid::SolidItems},
        boundary::{ConstrainAt, LoadAt, LoadStiffnessAt, NodalState},
        element::solid::viscoelastic::ViscoelasticElement,
        solid::{NodalDampingsSolid, NodalForcesSolid, NodalStiffnessesSolid},
    },
    math::{
        Current, Quantity, Tensor, TensorRank1, TensorRank2,
        integrate::{ImplicitDaeRoot, IntegrationError},
        optimize::RootFinding,
    },
    mechanics::Times,
    units::{Force, ForcePerLength, ForcePerVelocity, Time},
};
use core::{any::type_name, ops::Index};

type NodalForce<const D: usize> = TensorRank1<D, Current, Force>;
type NodalStiffness<const D: usize> = TensorRank2<D, Current, Current, ForcePerLength>;
type NodalDamping<const D: usize> = TensorRank2<D, Current, Current, ForcePerVelocity>;

pub trait ViscoelasticElements<const D: usize>
where
    Self: Elements,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_forces(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
    ) -> Result<NodalForcesSolid<D>, ElementModelError> {
        let mut nodal_forces = NodalForcesSolid::zero(nodal_coordinates.len());
        self.nodal_forces_into(nodal_coordinates, nodal_velocities, &mut nodal_forces)?;
        Ok(nodal_forces)
    }
    /// Adds the derivatives of the nodal forces with respect to the nodal coordinates,
    /// at the given velocities.
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError>;
    /// Computes the derivatives of the nodal forces with respect to the nodal coordinates,
    /// at the given velocities.
    fn nodal_stiffnesses(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
    ) -> Result<NodalStiffnessesSolid<D>, ElementModelError> {
        let mut nodal_stiffnesses = NodalStiffnessesSolid::zero(nodal_coordinates.len());
        self.nodal_stiffnesses_into(nodal_coordinates, nodal_velocities, &mut nodal_stiffnesses)?;
        Ok(nodal_stiffnesses)
    }
    /// Adds the derivatives of the nodal forces with respect to the nodal velocities.
    fn nodal_dampings_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_dampings: &mut NodalDampingsSolid<D>,
    ) -> Result<(), ElementModelError>;
    /// Computes the derivatives of the nodal forces with respect to the nodal velocities.
    fn nodal_dampings(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
    ) -> Result<NodalDampingsSolid<D>, ElementModelError> {
        let mut nodal_dampings = NodalDampingsSolid::zero(nodal_coordinates.len());
        self.nodal_dampings_into(nodal_coordinates, nodal_velocities, &mut nodal_dampings)?;
        Ok(nodal_dampings)
    }
}

impl<B> ViscoelasticElements<3> for B
where
    B: SolidItems,
    B::Model: Viscoelastic,
    B::Item: ViscoelasticElement<B::Model>,
    <B::Item as ViscoelasticElement<B::Model>>::Forces: Index<usize, Output = NodalForce<3>>,
    <B::Item as ViscoelasticElement<B::Model>>::Stiffnesses:
        Index<usize, Output: Index<usize, Output = NodalStiffness<3>>>,
    <B::Item as ViscoelasticElement<B::Model>>::Dampings:
        Index<usize, Output: Index<usize, Output = NodalDamping<3>>>,
    <B::Item as ViscoelasticElement<B::Model>>::Error: Locate,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
        nodal_forces: &mut NodalForcesSolid<3>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let forces = self
                .with_coordinates_and_velocities(
                    item,
                    nodal_coordinates,
                    nodal_velocities,
                    |coordinates, velocities| {
                        self.item(item)
                            .nodal_forces(self.model(), coordinates, velocities)
                    },
                )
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
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<3>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let nodes = self.nodes_of(item);
            let stiffnesses = self
                .with_coordinates_and_velocities(
                    item,
                    nodal_coordinates,
                    nodal_velocities,
                    |coordinates, velocities| {
                        self.item(item)
                            .nodal_stiffnesses(self.model(), coordinates, velocities)
                    },
                )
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
    fn nodal_dampings_into(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
        nodal_dampings: &mut NodalDampingsSolid<3>,
    ) -> Result<(), ElementModelError> {
        (0..self.number_of_items()).try_for_each(|item| {
            let nodes = self.nodes_of(item);
            let dampings = self
                .with_coordinates_and_velocities(
                    item,
                    nodal_coordinates,
                    nodal_velocities,
                    |coordinates, velocities| {
                        self.item(item)
                            .nodal_dampings(self.model(), coordinates, velocities)
                    },
                )
                .map_err(|error| {
                    ElementModelError::new(type_name::<Self>(), ItemError::new(item, error))
                })?;
            nodes.iter().enumerate().for_each(|(local_a, &node_a)| {
                nodes.iter().enumerate().for_each(|(local_b, &node_b)| {
                    nodal_dampings[node_a][node_b] += &dampings[local_a][local_b]
                })
            });
            Ok(())
        })
    }
}

impl<B, const D: usize> ViscoelasticElements<D> for Model<B, D>
where
    B: ViscoelasticElements<D>,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_forces_into(nodal_coordinates, nodal_velocities, nodal_forces)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_stiffnesses_into(nodal_coordinates, nodal_velocities, nodal_stiffnesses)
    }
    fn nodal_dampings_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_dampings: &mut NodalDampingsSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_dampings_into(nodal_coordinates, nodal_velocities, nodal_dampings)
    }
}

impl<B1, B2, const D: usize> ViscoelasticElements<D> for Blocks<B1, B2>
where
    B1: ViscoelasticElements<D>,
    B2: ViscoelasticElements<D>,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_forces: &mut NodalForcesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_forces_into(nodal_coordinates, nodal_velocities, nodal_forces)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_forces_into(nodal_coordinates, nodal_velocities, nodal_forces)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_stiffnesses: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_into(nodal_coordinates, nodal_velocities, nodal_stiffnesses)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_into(nodal_coordinates, nodal_velocities, nodal_stiffnesses)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_dampings_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_dampings: &mut NodalDampingsSolid<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_dampings_into(nodal_coordinates, nodal_velocities, nodal_dampings)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_dampings_into(nodal_coordinates, nodal_velocities, nodal_dampings)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
}

pub trait Root<const D: usize> {
    fn root(
        &self,
        boundary_conditions: &impl ConstrainAt<<NodalVelocities<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalDampingsSolid<D>>
         ),
        integrator: impl ImplicitDaeRoot<
            NodalForcesSolid<D>,
            NodalDampingsSolid<D>,
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
        >,
        time: &[Quantity<Time>],
        solver: impl RootFinding<NodalForcesSolid<D>, NodalDampingsSolid<D>, NodalVelocities<D>>,
    ) -> Result<(Times, NodalCoordinatesHistory<D>, NodalVelocitiesHistory<D>), IntegrationError>;
}

impl<B, const D: usize> Root<D> for Model<B, D>
where
    B: ViscoelasticElements<D>,
{
    fn root(
        &self,
        boundary_conditions: &impl ConstrainAt<<NodalVelocities<D> as NodalState>::Layout>,
        applied_loads: &(
             impl LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
             + LoadStiffnessAt<NodalCoordinates<D>, NodalDampingsSolid<D>>
         ),
        integrator: impl ImplicitDaeRoot<
            NodalForcesSolid<D>,
            NodalDampingsSolid<D>,
            NodalCoordinates<D>,
            NodalCoordinatesHistory<D>,
            NodalVelocitiesHistory<D>,
        >,
        time: &[Quantity<Time>],
        solver: impl RootFinding<NodalForcesSolid<D>, NodalDampingsSolid<D>, NodalVelocities<D>>,
    ) -> Result<(Times, NodalCoordinatesHistory<D>, NodalVelocitiesHistory<D>), IntegrationError>
    {
        integrator.integrate(
            |time: Quantity<Time>,
             nodal_coordinates: &NodalCoordinates<D>,
             nodal_velocities: &NodalVelocities<D>| {
                let mut nodal_forces = self.nodal_forces(nodal_coordinates, nodal_velocities)?;
                applied_loads.subtract_at(time, nodal_coordinates, &mut nodal_forces)?;
                Ok(nodal_forces)
            },
            |time: Quantity<Time>,
             nodal_coordinates: &NodalCoordinates<D>,
             nodal_velocities: &NodalVelocities<D>| {
                let mut nodal_dampings =
                    self.nodal_dampings(nodal_coordinates, nodal_velocities)?;
                applied_loads.add_stiffness_at(time, nodal_coordinates, &mut nodal_dampings)?;
                Ok(nodal_dampings)
            },
            solver,
            time,
            self.coordinates().clone().into(),
            |time: Quantity<Time>| boundary_conditions.constraint_at(time),
        )
    }
}
