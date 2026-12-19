#[cfg(test)]
mod test;

use crate::{
    domain::thickness::ThicknessElements,
    fem::{
        Model, NodalCoordinates,
        element::curve::{CurveFiniteElement, linear::Line, planar::PlanarCurveFiniteElement},
        solid::{
            NodalForcesSolid, NodalStiffnessesSolid,
            loads::{NodalAreas, PressureModel, PressureSides},
        },
    },
    geometry::mesh::SideSet,
    math::{Quantity, Tensor},
    units::{Area, Length, Stress},
};

impl<B> NodalAreas for Model<B, 2>
where
    B: ThicknessElements,
{
    /// The area that each node has of the sides of a side set.
    ///
    /// A side of an element in the plane is a line, and it has the area of the line extruded by
    /// the thickness of its element. Fails if the side set has no sides on the mesh, a side that
    /// is not a line, or an element that the model does not have.
    fn nodal_areas(&self, side_set: &SideSet) -> Result<Vec<Quantity<Area>>, String> {
        if side_set.faces().len() != side_set.sides().len() {
            return Err("The side set has no sides on the mesh.".to_string());
        }
        let mut areas = vec![Quantity::new(0.0); self.coordinates.len()];
        side_set
            .sides()
            .iter()
            .zip(side_set.faces())
            .try_for_each(|(&(element, _), face)| {
                let thickness = self.thickness_of_element(element).ok_or_else(|| {
                    format!(
                        "The side set has the element {element}, which the model does not have."
                    )
                })?;
                let &[a, b] = face.as_slice() else {
                    return Err(format!("A side with {} nodes is not a line.", face.len()));
                };
                face.iter()
                    .zip(Line::nodal_lengths(
                        &[self.coordinates[a].clone(), self.coordinates[b].clone()].into(),
                    ))
                    .for_each(|(&node, length)| areas[node] += length * thickness);
                Ok(())
            })?;
        Ok(areas)
    }
}

/// The edges of a model in the plane that a pressure is on, each with its two nodes and the
/// thickness of its element, which the force of a pressure per unit thickness is multiplied by.
#[derive(Clone, Debug)]
pub struct Edges(Vec<([usize; 2], Quantity<Length>)>);

impl<B> PressureModel<2> for Model<B, 2>
where
    B: ThicknessElements,
{
    type Sides = Edges;
    fn pressure_sides(&self, side_set: &SideSet) -> Result<Edges, String> {
        if side_set.faces().len() != side_set.sides().len() {
            return Err("The side set has no sides on the mesh.".to_string());
        }
        side_set
            .sides()
            .iter()
            .zip(side_set.faces())
            .map(|(&(element, _), face)| {
                let thickness = self.thickness_of_element(element).ok_or_else(|| {
                    format!(
                        "The side set has the element {element}, which the model does not have."
                    )
                })?;
                let &[a, b] = face.as_slice() else {
                    return Err(format!("A side with {} nodes is not a line.", face.len()));
                };
                Ok(([a, b], thickness))
            })
            .collect::<Result<_, _>>()
            .map(Edges)
    }
}

impl Edges {
    fn check(&self, coordinates: &NodalCoordinates<2>) -> Result<(), String> {
        match self
            .0
            .iter()
            .flat_map(|(nodes, _)| nodes)
            .any(|&node| node >= coordinates.len())
        {
            true => Err("The pressure is on a mesh with fewer nodes.".to_string()),
            false => Ok(()),
        }
    }
}

impl PressureSides<2> for Edges {
    fn subtract_pressure(
        &self,
        pressure: Quantity<Stress>,
        coordinates: &NodalCoordinates<2>,
        residual: &mut NodalForcesSolid<2>,
    ) -> Result<(), String> {
        self.check(coordinates)?;
        self.0.iter().for_each(|&(nodes, thickness)| {
            nodes
                .into_iter()
                .zip(Line::pressure_forces(
                    &nodes.map(|node| coordinates[node].clone()).into(),
                    pressure,
                ))
                .for_each(|(node, force)| residual[node] -= force * thickness)
        });
        Ok(())
    }
    fn add_pressure_stiffness(
        &self,
        pressure: Quantity<Stress>,
        coordinates: &NodalCoordinates<2>,
        tangent: &mut NodalStiffnessesSolid<2>,
    ) -> Result<(), String> {
        self.check(coordinates)?;
        self.0.iter().for_each(|&(nodes, thickness)| {
            nodes
                .into_iter()
                .zip(Line::<2>::pressure_stiffnesses(pressure))
                .for_each(|(node_a, row)| {
                    nodes
                        .into_iter()
                        .zip(row)
                        .for_each(|(node_b, block)| tangent[node_a][node_b] -= block * thickness)
                })
        });
        Ok(())
    }
}
