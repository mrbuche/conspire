#[cfg(feature = "gpu")]
use crate::domain::boundary::{DeviceForce, DeviceLoads};
use crate::{
    domain::{
        ElementModel, Model, NodalAccelerations, NodalCoordinates, NodalReferenceCoordinates,
        NodalVelocities,
        boundary::{
            Conservative, ConservativeAt, Layout, Load, LoadAt, LoadStiffness, LoadStiffnessAt,
            Loads, PowerAt, Solid, SolidThermal,
        },
        multiphysics::solid_thermal::{NodalForcesSolidThermal, NodalStatesSolidThermal},
        solid::{
            NodalForcesSolid,
            mass::{InertialMass, MassChoice},
        },
        volume::{NodalVolumeElements, NodalVolumes},
    },
    math::{Current, Quantity, Tensor, TensorRank1},
    mechanics::ReferenceCoordinate,
    units::{Acceleration, Energy, Force, Power, StressPerLength, Time, UnitMul, Volume},
};
use core::marker::PhantomData;

/// A layout whose degrees of freedom begin with the coordinates of a solid in `D` dimensions.
pub trait SolidLayout<const D: usize>: Layout {}

impl<const D: usize> SolidLayout<D> for Solid<D> {}

impl<const D: usize> SolidLayout<D> for SolidThermal<D> {}

/// Forces on the nodes of a solid that do not change as the body deforms.
#[derive(Clone, Debug)]
pub struct DeadLoad<const D: usize = 3> {
    reference: NodalCoordinates<D>,
    forces: NodalForcesSolid<D>,
}

impl<const D: usize> DeadLoad<D> {
    pub(crate) fn new(
        coordinates: &NodalReferenceCoordinates<D>,
        forces: NodalForcesSolid<D>,
    ) -> Result<Self, String> {
        if coordinates.len() == forces.len() {
            Ok(Self {
                reference: coordinates.clone().into(),
                forces,
            })
        } else {
            Err("There must be exactly one force for each node.".to_string())
        }
    }
    fn check(&self, nodes: usize) -> Result<(), String> {
        if nodes == self.reference.len() {
            Ok(())
        } else {
            Err("The load is on a mesh with another number of nodes.".to_string())
        }
    }
}

impl<L, T> Loads<L, T> {
    /// Adds the weight of a body, which is the force of an acceleration on the masses of its nodes.
    ///
    /// The masses are those of `mass` ([`Lumped`](crate::domain::lumping::Lumped) or
    /// [`Consistent`](crate::domain::lumping::Consistent)) that the blocks of the model
    /// make, as they are for a run of dynamics that is given the same choice, and the
    /// acceleration is the same at every node.
    pub fn body_acceleration<B, C, const D: usize>(
        self,
        model: &Model<B, D>,
        mass: C,
        acceleration: &TensorRank1<D, Current, Acceleration>,
    ) -> Result<Loads<L, (T, DeadLoad<D>)>, String>
    where
        L: SolidLayout<D>,
        C: MassChoice<Model<B, D>, D>,
    {
        let accelerations = model
            .coordinates
            .iter()
            .map(|_| acceleration.clone())
            .collect::<NodalAccelerations<D>>();
        self.nodal_forces(
            &model.coordinates,
            mass.masses(model).inertial_forces(&accelerations),
        )
    }
}

impl<L, T> Loads<L, T> {
    /// Adds a force on each node, such as the weight of a body.
    pub fn nodal_forces<const D: usize>(
        self,
        coordinates: &NodalReferenceCoordinates<D>,
        forces: NodalForcesSolid<D>,
    ) -> Result<Loads<L, (T, DeadLoad<D>)>, String>
    where
        L: SolidLayout<D>,
    {
        Ok(self.with(DeadLoad::new(coordinates, forces)?))
    }
}

impl<X, J, const D: usize> LoadStiffness<X, J> for DeadLoad<D> {}

impl<X, J, const D: usize> LoadStiffnessAt<X, J> for DeadLoad<D> {}

impl<W, G, X, J, const D: usize> LoadStiffnessAt<X, J> for TimedLoad<W, G, D> {}

impl<const D: usize> Load<NodalCoordinates<D>, NodalForcesSolid<D>> for DeadLoad<D> {
    fn subtract_from(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.check(nodal_coordinates.len())?;
        residual
            .iter_mut()
            .zip(&self.forces)
            .for_each(|(residual, force)| *residual -= force);
        Ok(())
    }
}

impl<const D: usize> LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>> for DeadLoad<D> {
    fn subtract_at(
        &self,
        _: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.subtract_from(nodal_coordinates, residual)
    }
}

#[cfg(feature = "gpu")]
impl DeviceLoads for DeadLoad {
    fn device_forces(&self, each: &mut impl FnMut(DeviceForce)) {
        each(DeviceForce::Constant(
            self.forces
                .iter()
                .flat_map(|force| force.iter().map(|component| component.value()))
                .collect(),
        ));
    }
    fn device_weighted(&self) -> usize {
        0
    }
    fn device_components(&self, which: usize, _: Quantity<Time>) -> [f64; 3] {
        panic!("there is no force of time {which}, as a force that does not change is not one")
    }
}

impl<const D: usize> Conservative<NodalCoordinates<D>, Quantity<Energy>> for DeadLoad<D> {
    fn potential_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, String> {
        self.check(nodal_coordinates.len())?;
        Ok(-nodal_coordinates
            .iter()
            .zip(&self.reference)
            .zip(&self.forces)
            .map(|((coordinate, reference), force)| force * &(coordinate - reference))
            .sum::<Quantity<Energy>>())
    }
}

impl<const D: usize> Load<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>> for DeadLoad<D> {
    fn subtract_from(
        &self,
        nodal_states: &NodalStatesSolidThermal<D>,
        residual: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), String> {
        self.check(nodal_states.len())?;
        residual
            .iter_mut()
            .zip(&self.forces)
            .for_each(|(residual, force)| residual.0 -= force);
        Ok(())
    }
}

impl<const D: usize> LoadAt<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
    for DeadLoad<D>
{
    fn subtract_at(
        &self,
        _: Quantity<Time>,
        nodal_states: &NodalStatesSolidThermal<D>,
        residual: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), String> {
        self.subtract_from(nodal_states, residual)
    }
}

impl<const D: usize> ConservativeAt<NodalCoordinates<D>, Quantity<Energy>> for DeadLoad<D> {
    fn potential_energy_at(
        &self,
        _: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, String> {
        self.potential_energy(nodal_coordinates)
    }
}

impl<const D: usize> PowerAt<NodalCoordinates<D>, NodalVelocities<D>, Quantity<Power>>
    for DeadLoad<D>
{
    fn power_at(
        &self,
        _: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
    ) -> Result<Quantity<Power>, String> {
        self.check(nodal_coordinates.len())?;
        Ok(-nodal_velocities
            .iter()
            .zip(&self.forces)
            .map(|(velocity, force)| force * velocity)
            .sum::<Quantity<Power>>())
    }
}

/// A force per unit volume, such as a weight.
pub type BodyForce<const D: usize = 3> = TensorRank1<D, Current, StressPerLength>;

type WithBodyForce<L, T, const D: usize = 3> = Result<Loads<L, (T, DeadLoad<D>)>, String>;
type WithTimedBodyForce<L, T, G, const D: usize = 3> =
    Result<Loads<L, (T, TimedLoad<Volume, G, D>)>, String>;

impl<L, T> Loads<L, T> {
    /// Adds a force per unit reference volume, the same at every node.
    pub fn body_force<const D: usize>(
        self,
        coordinates: &NodalReferenceCoordinates<D>,
        volumes: &NodalVolumes,
        force: &BodyForce<D>,
    ) -> WithBodyForce<L, T, D>
    where
        L: SolidLayout<D>,
    {
        self.nodal_forces(
            coordinates,
            volumes.iter().map(|&volume| force * volume).collect(),
        )
    }
    /// Adds a force per unit reference volume that is a function of position, which is
    /// integrated against the shape functions of the nodes at the samples of the elements.
    pub fn body_force_field<const D: usize>(
        self,
        model: &(impl NodalVolumeElements<D> + ElementModel<D>),
        field: impl Fn(&ReferenceCoordinate<D>) -> BodyForce<D>,
    ) -> WithBodyForce<L, T, D>
    where
        L: SolidLayout<D>,
    {
        let coordinates = model.coordinates();
        let mut forces = NodalForcesSolid::<D>::zero(coordinates.len());
        model.for_each_sample(coordinates, &mut |node, position, volume| {
            forces[node] += &field(position) * volume
        });
        self.nodal_forces(coordinates, forces)
    }
    /// Adds a force per unit reference volume that is a function of time.
    pub fn body_force_with<const D: usize, G>(
        self,
        coordinates: &NodalReferenceCoordinates<D>,
        volumes: &NodalVolumes,
        force: G,
    ) -> WithTimedBodyForce<L, T, G, D>
    where
        L: SolidLayout<D>,
        G: Fn(Quantity<Time>) -> BodyForce<D>,
    {
        Ok(self.with(TimedLoad::new(
            coordinates,
            volumes.iter().copied().collect(),
            force,
        )?))
    }
}

/// A force per unit of some measure, such as area or volume, on the nodes of a solid, whose
/// force does not change as the body deforms, and is a function of time.
pub struct TimedLoad<W, G, const D: usize = 3> {
    weights: Vec<Quantity<W>>,
    reference: NodalCoordinates<D>,
    density: G,
    unit: PhantomData<W>,
}

impl<W, G, const D: usize> TimedLoad<W, G, D> {
    pub(crate) fn new(
        coordinates: &NodalReferenceCoordinates<D>,
        weights: Vec<Quantity<W>>,
        density: G,
    ) -> Result<Self, String> {
        if weights.len() == coordinates.len() {
            Ok(Self {
                weights,
                reference: coordinates.clone().into(),
                density,
                unit: PhantomData,
            })
        } else {
            Err("There must be exactly one weight for each node.".to_string())
        }
    }
}

impl<W, U, G, const D: usize> TimedLoad<W, G, D>
where
    G: Fn(Quantity<Time>) -> TensorRank1<D, Current, U>,
    U: UnitMul<W, Output = Force>,
{
    fn forces(&self, time: Quantity<Time>, nodes: usize) -> Result<NodalForcesSolid<D>, String> {
        if nodes != self.weights.len() {
            return Err("The load is on a mesh with another number of nodes.".to_string());
        }
        let density = (self.density)(time);
        Ok(self
            .weights
            .iter()
            .map(|&weight| &density * weight)
            .collect())
    }
}

impl<W, U, G, const D: usize> LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>>
    for TimedLoad<W, G, D>
where
    G: Fn(Quantity<Time>) -> TensorRank1<D, Current, U>,
    U: UnitMul<W, Output = Force>,
{
    fn subtract_at(
        &self,
        time: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        residual
            .iter_mut()
            .zip(self.forces(time, nodal_coordinates.len())?)
            .for_each(|(residual, force)| *residual -= force);
        Ok(())
    }
}

#[cfg(feature = "gpu")]
impl<W, U, G> DeviceLoads for TimedLoad<W, G>
where
    G: Fn(Quantity<Time>) -> TensorRank1<3, Current, U>,
    U: UnitMul<W, Output = Force>,
{
    fn device_forces(&self, each: &mut impl FnMut(DeviceForce)) {
        each(DeviceForce::Weighted(
            self.weights.iter().map(|weight| weight.value()).collect(),
        ));
    }
    fn device_weighted(&self) -> usize {
        1
    }
    fn device_components(&self, which: usize, time: Quantity<Time>) -> [f64; 3] {
        assert_eq!(
            which, 0,
            "there is only one force of time in a force of time"
        );
        let density = (self.density)(time);
        [density[0].value(), density[1].value(), density[2].value()]
    }
}

impl<W, U, G, const D: usize> ConservativeAt<NodalCoordinates<D>, Quantity<Energy>>
    for TimedLoad<W, G, D>
where
    G: Fn(Quantity<Time>) -> TensorRank1<D, Current, U>,
    U: UnitMul<W, Output = Force>,
{
    fn potential_energy_at(
        &self,
        time: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, String> {
        Ok(-nodal_coordinates
            .iter()
            .zip(&self.reference)
            .zip(self.forces(time, nodal_coordinates.len())?)
            .map(|((coordinate, reference), force)| force * &(coordinate - reference))
            .sum::<Quantity<Energy>>())
    }
}

impl<W, U, G, const D: usize> PowerAt<NodalCoordinates<D>, NodalVelocities<D>, Quantity<Power>>
    for TimedLoad<W, G, D>
where
    G: Fn(Quantity<Time>) -> TensorRank1<D, Current, U>,
    U: UnitMul<W, Output = Force>,
{
    fn power_at(
        &self,
        time: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
    ) -> Result<Quantity<Power>, String> {
        Ok(-nodal_velocities
            .iter()
            .zip(self.forces(time, nodal_coordinates.len())?)
            .map(|(velocity, force)| force * velocity)
            .sum::<Quantity<Power>>())
    }
}

impl<W, U, G, const D: usize> LoadAt<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
    for TimedLoad<W, G, D>
where
    G: Fn(Quantity<Time>) -> TensorRank1<D, Current, U>,
    U: UnitMul<W, Output = Force>,
{
    fn subtract_at(
        &self,
        time: Quantity<Time>,
        nodal_states: &NodalStatesSolidThermal<D>,
        residual: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), String> {
        residual
            .iter_mut()
            .zip(self.forces(time, nodal_states.len())?)
            .for_each(|(residual, force)| residual.0 -= force);
        Ok(())
    }
}
