#[cfg(test)]
mod test;

use crate::{
    domain::thickness::ThicknessElements,
    fem::{
        Model,
        element::curve::{CurveFiniteElement, linear::Line},
        solid::loads::NodalAreas,
    },
    geometry::mesh::SideSet,
    math::{Quantity, Tensor},
    units::Area,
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
