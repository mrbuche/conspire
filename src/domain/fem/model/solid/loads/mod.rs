#[cfg(test)]
mod test;

use crate::{
    domain::{
        boundary::{Load, LoadAt, LoadStiffness, LoadStiffnessAt, Loads},
        multiphysics::solid_thermal::{
            NodalForcesSolidThermal, NodalStatesSolidThermal, NodalStiffnessesSolidThermal,
            split_states,
        },
        solid::loads::{DeadLoad, SolidLayout, TimedLoad},
    },
    fem::{
        Model, NodalCoordinates, NodalReferenceCoordinates,
        element::{
            ElementNodalCoordinates, ElementNodalReferenceCoordinates,
            surface::{
                ElementNodalAreas, SurfaceFiniteElement,
                linear::{Quadrilateral, Triangle},
            },
        },
        solid::{NodalForcesSolid, NodalStiffnessesSolid},
    },
    geometry::mesh::SideSet,
    math::{Current, Quantity, Tensor, TensorRank1, TensorRank2List2D, TensorTuple},
    mechanics::{ForceList, Traction},
    units::{Area, ForcePerLength, Stress, Time},
};

/// The area that each node has of the faces of a side set.
///
/// Fails if the side set has no faces, or a face that is not a triangle or a quadrilateral.
pub fn nodal_areas(
    coordinates: &NodalReferenceCoordinates<3>,
    side_set: &SideSet,
) -> Result<Vec<Quantity<Area>>, String> {
    if side_set.faces().len() != side_set.sides().len() {
        return Err("The side set has no faces on the mesh.".to_string());
    }
    let mut areas = vec![Quantity::<Area>::new(0.0); coordinates.len()];
    side_set
        .faces()
        .iter()
        .try_for_each(|face| match *face.as_slice() {
            [a, b, c] => {
                add_areas(
                    face,
                    Triangle::nodal_areas(&ElementNodalReferenceCoordinates::from([
                        coordinates[a].clone(),
                        coordinates[b].clone(),
                        coordinates[c].clone(),
                    ])),
                    &mut areas,
                );
                Ok(())
            }
            [a, b, c, d] => {
                add_areas(
                    face,
                    Quadrilateral::nodal_areas(&ElementNodalReferenceCoordinates::from([
                        coordinates[a].clone(),
                        coordinates[b].clone(),
                        coordinates[c].clone(),
                        coordinates[d].clone(),
                    ])),
                    &mut areas,
                );
                Ok(())
            }
            _ => Err(format!(
                "A face with {} nodes is not a triangle or a quadrilateral.",
                face.len()
            )),
        })?;
    Ok(areas)
}

/// The nodal forces of a dead traction per unit reference area on the faces of a side set.
///
/// Fails if the side set has no faces, or a face that is not a triangle or a quadrilateral.
pub fn traction_forces(
    coordinates: &NodalReferenceCoordinates<3>,
    side_set: &SideSet,
    traction: &Traction,
) -> Result<NodalForcesSolid<3>, String> {
    Ok(nodal_areas(coordinates, side_set)?
        .into_iter()
        .map(|area| traction * area)
        .collect())
}

/// A model whose elements have sides, each of which has an area at its nodes.
pub trait NodalAreas {
    /// The area that each node has of the sides of a side set.
    fn nodal_areas(&self, side_set: &SideSet) -> Result<Vec<Quantity<Area>>, String>;
}

impl<B> NodalAreas for Model<B, 3> {
    /// The area that each node has of the faces of a side set.
    ///
    /// Fails if the side set has no faces, or a face that is not a triangle or a quadrilateral.
    fn nodal_areas(&self, side_set: &SideSet) -> Result<Vec<Quantity<Area>>, String> {
        nodal_areas(&self.coordinates, side_set)
    }
}

impl<L, T> Loads<L, T> {
    /// Adds a dead traction per unit reference area on the sides of a side set.
    pub fn traction<B, const D: usize>(
        self,
        model: &Model<B, D>,
        side_set: &SideSet,
        traction: &TensorRank1<D, Current, Stress>,
    ) -> Result<Loads<L, (T, DeadLoad<D>)>, String>
    where
        L: SolidLayout<D>,
        Model<B, D>: NodalAreas,
    {
        Ok(self.with(DeadLoad::new(
            &model.coordinates,
            model
                .nodal_areas(side_set)?
                .into_iter()
                .map(|area| traction * area)
                .collect(),
        )?))
    }
}

/// A traction per unit reference area on the faces of a side set, whose force does not change
/// as the body deforms, and is a function of time.
pub type TimedTraction<G, const D: usize = 3> = TimedLoad<Area, G, D>;

type WithTimedTraction<L, T, G, const D: usize> =
    Result<Loads<L, (T, TimedTraction<G, D>)>, String>;

impl<L, T> Loads<L, T> {
    /// Adds a dead traction per unit reference area on the sides of a side set, that is a
    /// function of time.
    pub fn traction_with<B, G, const D: usize>(
        self,
        model: &Model<B, D>,
        side_set: &SideSet,
        traction: G,
    ) -> WithTimedTraction<L, T, G, D>
    where
        L: SolidLayout<D>,
        Model<B, D>: NodalAreas,
        G: Fn(Quantity<Time>) -> TensorRank1<D, Current, Stress>,
    {
        Ok(self.with(TimedLoad::new(
            &model.coordinates,
            model.nodal_areas(side_set)?,
            traction,
        )?))
    }
}

/// The faces of a side set as lists of nodes of triangles and quadrilaterals.
fn faces_of(side_set: &SideSet) -> Result<Vec<Vec<usize>>, String> {
    if side_set.faces().len() != side_set.sides().len() {
        return Err("The side set has no faces on the mesh.".to_string());
    }
    side_set
        .faces()
        .iter()
        .try_for_each(|face| match face.len() {
            3 | 4 => Ok(()),
            nodes => Err(format!(
                "A face with {nodes} nodes is not a triangle or a quadrilateral."
            )),
        })?;
    Ok(side_set.faces().to_vec())
}

/// The faces of a model in space that a pressure is on, as lists of nodes.
#[derive(Clone, Debug)]
pub struct Faces(Vec<Vec<usize>>);

/// What a pressure needs of the sides that it is on, in `D` dimensions of space: the forces and
/// the stiffnesses that follow them as the body deforms.
pub trait PressureSides<const D: usize> {
    /// Subtracts the forces of a pressure from the residual.
    fn subtract_pressure(
        &self,
        pressure: Quantity<Stress>,
        coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String>;
    /// Subtracts the derivatives of the forces of a pressure from the tangent.
    fn add_pressure_stiffness(
        &self,
        pressure: Quantity<Stress>,
        coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), String>;
}

/// A model whose sides can be loaded by a pressure.
pub trait PressureModel<const D: usize> {
    /// The sides of a side set that a pressure is on.
    type Sides: PressureSides<D>;
    /// The sides of a side set, which fails if it has none on the mesh or any that a pressure
    /// cannot be on.
    fn pressure_sides(&self, side_set: &SideSet) -> Result<Self::Sides, String>;
}

impl<B> PressureModel<3> for Model<B, 3> {
    type Sides = Faces;
    fn pressure_sides(&self, side_set: &SideSet) -> Result<Faces, String> {
        faces_of(side_set).map(Faces)
    }
}

impl PressureSides<3> for Faces {
    fn subtract_pressure(
        &self,
        pressure: Quantity<Stress>,
        coordinates: &NodalCoordinates<3>,
        residual: &mut NodalForcesSolid<3>,
    ) -> Result<(), String> {
        subtract_pressure(&self.0, pressure, coordinates, residual)
    }
    fn add_pressure_stiffness(
        &self,
        pressure: Quantity<Stress>,
        coordinates: &NodalCoordinates<3>,
        tangent: &mut NodalStiffnessesSolid<3>,
    ) -> Result<(), String> {
        add_pressure_stiffness(&self.0, pressure, coordinates, tangent)
    }
}

/// A pressure on the sides of a side set that follows them as the body deforms, which pushes into
/// the body when it is positive.
pub struct Pressure<S = Faces> {
    sides: S,
    pressure: Quantity<Stress>,
}

/// A pressure on the sides of a side set that follows them as the body deforms, and is a function
/// of time.
pub struct TimedPressure<G, S = Faces> {
    sides: S,
    pressure: G,
}

type Sides<B, const D: usize> = <Model<B, D> as PressureModel<D>>::Sides;

type WithPressure<L, T, B, const D: usize> = Result<Loads<L, (T, Pressure<Sides<B, D>>)>, String>;

type WithTimedPressure<L, T, G, B, const D: usize> =
    Result<Loads<L, (T, TimedPressure<G, Sides<B, D>>)>, String>;

impl<L, T> Loads<L, T> {
    /// Adds a pressure on the sides of a side set, which follows them as the body deforms.
    pub fn pressure<B, const D: usize>(
        self,
        model: &Model<B, D>,
        side_set: &SideSet,
        pressure: Quantity<Stress>,
    ) -> WithPressure<L, T, B, D>
    where
        L: SolidLayout<D>,
        Model<B, D>: PressureModel<D>,
    {
        Ok(self.with(Pressure {
            sides: model.pressure_sides(side_set)?,
            pressure,
        }))
    }
    /// Adds a pressure on the sides of a side set, which follows them as the body deforms, and is
    /// a function of time.
    pub fn pressure_with<B, G, const D: usize>(
        self,
        model: &Model<B, D>,
        side_set: &SideSet,
        pressure: G,
    ) -> WithTimedPressure<L, T, G, B, D>
    where
        L: SolidLayout<D>,
        Model<B, D>: PressureModel<D>,
        G: Fn(Quantity<Time>) -> Quantity<Stress>,
    {
        Ok(self.with(TimedPressure {
            sides: model.pressure_sides(side_set)?,
            pressure,
        }))
    }
}

fn face_coordinates<const N: usize>(
    coordinates: &NodalCoordinates<3>,
    face: &[usize],
) -> ElementNodalCoordinates<N> {
    face.iter().map(|&node| coordinates[node].clone()).collect()
}

fn check(faces: &[Vec<usize>], coordinates: &NodalCoordinates<3>) -> Result<(), String> {
    match faces
        .iter()
        .flatten()
        .any(|&node| node >= coordinates.len())
    {
        true => Err("The pressure is on a mesh with fewer nodes.".to_string()),
        false => Ok(()),
    }
}

fn add_areas<const N: usize>(
    face: &[usize],
    nodal_areas: ElementNodalAreas<N>,
    areas: &mut [Quantity<Area>],
) {
    face.iter()
        .zip(nodal_areas)
        .for_each(|(&node, area)| areas[node] += area)
}

fn subtract_forces<const N: usize>(
    face: &[usize],
    forces: ForceList<N>,
    residual: &mut NodalForcesSolid<3>,
) {
    face.iter()
        .zip(forces)
        .for_each(|(&node, force)| residual[node] -= force)
}

fn subtract_stiffnesses<const N: usize>(
    face: &[usize],
    blocks: TensorRank2List2D<3, Current, Current, N, N, ForcePerLength>,
    tangent: &mut NodalStiffnessesSolid<3>,
) {
    face.iter().zip(blocks).for_each(|(&node_a, row)| {
        face.iter()
            .zip(row)
            .for_each(|(&node_b, block)| tangent[node_a][node_b] -= block)
    })
}

fn subtract_pressure(
    faces: &[Vec<usize>],
    pressure: Quantity<Stress>,
    coordinates: &NodalCoordinates<3>,
    residual: &mut NodalForcesSolid<3>,
) -> Result<(), String> {
    check(faces, coordinates)?;
    faces.iter().for_each(|face| match face.len() {
        3 => subtract_forces(
            face,
            Triangle::pressure_forces(&face_coordinates(coordinates, face), pressure),
            residual,
        ),
        4 => subtract_forces(
            face,
            Quadrilateral::pressure_forces(&face_coordinates(coordinates, face), pressure),
            residual,
        ),
        _ => panic!(),
    });
    Ok(())
}

fn add_pressure_stiffness(
    faces: &[Vec<usize>],
    pressure: Quantity<Stress>,
    coordinates: &NodalCoordinates<3>,
    tangent: &mut NodalStiffnessesSolid<3>,
) -> Result<(), String> {
    check(faces, coordinates)?;
    faces.iter().for_each(|face| match face.len() {
        3 => subtract_stiffnesses(
            face,
            Triangle::pressure_stiffnesses(&face_coordinates(coordinates, face), pressure),
            tangent,
        ),
        4 => subtract_stiffnesses(
            face,
            Quadrilateral::pressure_stiffnesses(&face_coordinates(coordinates, face), pressure),
            tangent,
        ),
        _ => panic!(),
    });
    Ok(())
}

fn subtract_pressure_coupled<S, const D: usize>(
    sides: &S,
    pressure: Quantity<Stress>,
    states: &NodalStatesSolidThermal<D>,
    residual: &mut NodalForcesSolidThermal<D>,
) -> Result<(), String>
where
    S: PressureSides<D>,
{
    let (coordinates, _) = split_states(states);
    let mut forces = NodalForcesSolid::zero(coordinates.len());
    sides.subtract_pressure(pressure, &coordinates, &mut forces)?;
    residual
        .iter_mut()
        .zip(forces)
        .for_each(|(residual, force)| residual.0 += force);
    Ok(())
}

fn add_pressure_stiffness_coupled<S, const D: usize>(
    sides: &S,
    pressure: Quantity<Stress>,
    states: &NodalStatesSolidThermal<D>,
    tangent: &mut NodalStiffnessesSolidThermal<D>,
) -> Result<(), String>
where
    S: PressureSides<D>,
{
    let (coordinates, _) = split_states(states);
    let mut stiffnesses = NodalStiffnessesSolid::zero(coordinates.len());
    sides.add_pressure_stiffness(pressure, &coordinates, &mut stiffnesses)?;
    stiffnesses.iter().enumerate().for_each(|(a, row)| {
        row.entries().for_each(|(b, stiffness)| {
            tangent[a][b] += TensorTuple(
                TensorTuple(stiffness.clone(), Default::default()),
                TensorTuple(Default::default(), Default::default()),
            )
        })
    });
    Ok(())
}

impl<S, const D: usize> Load<NodalCoordinates<D>, NodalForcesSolid<D>> for Pressure<S>
where
    S: PressureSides<D>,
{
    fn subtract_from(
        &self,
        coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.sides
            .subtract_pressure(self.pressure, coordinates, residual)
    }
}

impl<S, const D: usize> LoadStiffness<NodalCoordinates<D>, NodalStiffnessesSolid<D>> for Pressure<S>
where
    S: PressureSides<D>,
{
    fn add_stiffness_to(
        &self,
        coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), String> {
        self.sides
            .add_pressure_stiffness(self.pressure, coordinates, tangent)
    }
}

impl<S, const D: usize> LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>> for Pressure<S>
where
    S: PressureSides<D>,
{
    fn subtract_at(
        &self,
        _: Quantity<Time>,
        coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.subtract_from(coordinates, residual)
    }
}

impl<S, const D: usize> LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
    for Pressure<S>
where
    S: PressureSides<D>,
{
    fn add_stiffness_at(
        &self,
        _: Quantity<Time>,
        coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), String> {
        self.add_stiffness_to(coordinates, tangent)
    }
}

impl<S, const D: usize> Load<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>> for Pressure<S>
where
    S: PressureSides<D>,
{
    fn subtract_from(
        &self,
        states: &NodalStatesSolidThermal<D>,
        residual: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), String> {
        subtract_pressure_coupled(&self.sides, self.pressure, states, residual)
    }
}

impl<S, const D: usize> LoadStiffness<NodalStatesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
    for Pressure<S>
where
    S: PressureSides<D>,
{
    fn add_stiffness_to(
        &self,
        states: &NodalStatesSolidThermal<D>,
        tangent: &mut NodalStiffnessesSolidThermal<D>,
    ) -> Result<(), String> {
        add_pressure_stiffness_coupled(&self.sides, self.pressure, states, tangent)
    }
}

impl<S, const D: usize> LoadAt<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
    for Pressure<S>
where
    S: PressureSides<D>,
{
    fn subtract_at(
        &self,
        _: Quantity<Time>,
        states: &NodalStatesSolidThermal<D>,
        residual: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), String> {
        self.subtract_from(states, residual)
    }
}

impl<S, const D: usize> LoadStiffnessAt<NodalStatesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
    for Pressure<S>
where
    S: PressureSides<D>,
{
    fn add_stiffness_at(
        &self,
        _: Quantity<Time>,
        states: &NodalStatesSolidThermal<D>,
        tangent: &mut NodalStiffnessesSolidThermal<D>,
    ) -> Result<(), String> {
        self.add_stiffness_to(states, tangent)
    }
}

impl<G, S, const D: usize> LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>> for TimedPressure<G, S>
where
    G: Fn(Quantity<Time>) -> Quantity<Stress>,
    S: PressureSides<D>,
{
    fn subtract_at(
        &self,
        time: Quantity<Time>,
        coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.sides
            .subtract_pressure((self.pressure)(time), coordinates, residual)
    }
}

impl<G, S, const D: usize> LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>>
    for TimedPressure<G, S>
where
    G: Fn(Quantity<Time>) -> Quantity<Stress>,
    S: PressureSides<D>,
{
    fn add_stiffness_at(
        &self,
        time: Quantity<Time>,
        coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), String> {
        self.sides
            .add_pressure_stiffness((self.pressure)(time), coordinates, tangent)
    }
}

impl<G, S, const D: usize> LoadAt<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
    for TimedPressure<G, S>
where
    G: Fn(Quantity<Time>) -> Quantity<Stress>,
    S: PressureSides<D>,
{
    fn subtract_at(
        &self,
        time: Quantity<Time>,
        states: &NodalStatesSolidThermal<D>,
        residual: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), String> {
        subtract_pressure_coupled(&self.sides, (self.pressure)(time), states, residual)
    }
}

impl<G, S, const D: usize>
    LoadStiffnessAt<NodalStatesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
    for TimedPressure<G, S>
where
    G: Fn(Quantity<Time>) -> Quantity<Stress>,
    S: PressureSides<D>,
{
    fn add_stiffness_at(
        &self,
        time: Quantity<Time>,
        states: &NodalStatesSolidThermal<D>,
        tangent: &mut NodalStiffnessesSolidThermal<D>,
    ) -> Result<(), String> {
        add_pressure_stiffness_coupled(&self.sides, (self.pressure)(time), states, tangent)
    }
}
