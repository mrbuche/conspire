#[cfg(test)]
mod test;

use crate::{
    domain::element::lumped::LumpedElement,
    math::{CrossProduct, Quantity, Scalar, Tensor, TensorVector},
    mechanics::ReferenceCoordinate,
    units::{Density, Mass, Volume},
    vem::{
        NodalReferenceCoordinates,
        element::{Element, VirtualElement},
    },
};

pub type ElementNodalLumpedMasses = TensorVector<Quantity<Mass>>;

pub trait LumpedMassVirtualElement
where
    Self: VirtualElement,
{
    fn nodal_lumped_masses(
        &self,
        density: Quantity<Density>,
        nodal_reference_coordinates: &NodalReferenceCoordinates,
    ) -> ElementNodalLumpedMasses;
    /// The volume that each node has of the element, whose sum is its volume.
    fn nodal_volumes(
        &self,
        nodal_reference_coordinates: &NodalReferenceCoordinates,
    ) -> Vec<Quantity<Volume>>;
}

impl LumpedMassVirtualElement for Element {
    fn nodal_volumes(
        &self,
        nodal_reference_coordinates: &NodalReferenceCoordinates,
    ) -> Vec<Quantity<Volume>> {
        lumping_fractions(self, nodal_reference_coordinates)
            .into_iter()
            .map(|fraction| self.volume() * fraction)
            .collect()
    }
    fn nodal_lumped_masses(
        &self,
        density: Quantity<Density>,
        nodal_reference_coordinates: &NodalReferenceCoordinates,
    ) -> ElementNodalLumpedMasses {
        let mass = density * self.volume();
        lumping_fractions(self, nodal_reference_coordinates)
            .into_iter()
            .map(|fraction| mass * fraction)
            .collect()
    }
}

/// The share of the element that each node has, by diagonal scaling of the mass matrix.
///
/// The diagonal of the mass matrix is the integral of the squared projected basis function,
/// computed exactly over the signed tetrahedra of the faces, plus the stabilization of the node.
/// The signed tetrahedra sum to the polyhedron by the divergence theorem, so none of them
/// has to be valid.
pub(crate) fn lumping_fractions(
    element: &Element,
    nodal_reference_coordinates: &NodalReferenceCoordinates,
) -> Vec<Quantity> {
    let number_of_nodes = nodal_reference_coordinates.len() as Scalar;
    let center = nodal_reference_coordinates
        .iter()
        .sum::<ReferenceCoordinate>()
        / number_of_nodes;
    let mut tetrahedra = Vec::new();
    element.faces_nodes().iter().for_each(|face_nodes| {
        let face_center = face_nodes
            .iter()
            .map(|&node| &nodal_reference_coordinates[node])
            .sum::<ReferenceCoordinate>()
            / (face_nodes.len() as Scalar);
        (0..face_nodes.len()).for_each(|spot| {
            let offsets = [
                &face_center - &center,
                &nodal_reference_coordinates[face_nodes[(spot + 1) % face_nodes.len()]] - &center,
                &nodal_reference_coordinates[face_nodes[spot]] - &center,
            ];
            let volume = (&offsets[0] * &offsets[1].cross(&offsets[2])) / 6.0;
            tetrahedra.push((volume, offsets));
        })
    });
    let volume = element.volume();
    let flip = (tetrahedra
        .iter()
        .map(|(volume, _)| volume)
        .sum::<Quantity<_>>()
        < Quantity::default())
        != (volume < Quantity::default());
    let diagonal = element.gradient_vectors()[0]
        .iter()
        .enumerate()
        .map(|(node, gradient_vector)| {
            let projected = tetrahedra
                .iter()
                .map(|(tetrahedron_volume, offsets)| {
                    let values = offsets.each_ref().map(|offset| gradient_vector * offset);
                    let sum: Quantity = values.iter().sum();
                    let squares: Quantity = values.iter().map(|value| value * value).sum();
                    tetrahedron_volume
                        * (Quantity::new(1.0 / (number_of_nodes * number_of_nodes))
                            + sum * (0.5 / number_of_nodes)
                            + (squares + sum * sum) * 0.05)
                })
                .sum::<Quantity<_>>();
            (if flip { -projected } else { projected })
                + volume * element.stabilization.gram(node, node)
        })
        .collect::<Vec<_>>();
    let trace = diagonal.iter().sum::<Quantity<_>>();
    diagonal.into_iter().map(|entry| entry / trace).collect()
}

impl LumpedElement<Density> for Element {
    type Coordinates = NodalReferenceCoordinates;
    type Properties = Quantity<Density>;
    type Lumped = ElementNodalLumpedMasses;
    fn nodal_lumped(
        &self,
        &density: &Self::Properties,
        reference_coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        LumpedMassVirtualElement::nodal_lumped_masses(self, density, reference_coordinates)
    }
}
