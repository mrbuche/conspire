use crate::{
    domain::element::lumped::VolumeElement,
    math::{Quantity, Scalar, Tensor},
    mechanics::ReferenceCoordinate,
    units::Volume,
    vem::{
        NodalReferenceCoordinates,
        element::{Element, solid::mass::LumpedMassVirtualElement},
    },
};

impl VolumeElement for Element {
    type Coordinates = NodalReferenceCoordinates;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate, Quantity<Volume>),
    ) {
        let center = reference_coordinates.iter().sum::<ReferenceCoordinate>()
            / reference_coordinates.len() as Scalar;
        self.nodal_volumes(reference_coordinates)
            .into_iter()
            .enumerate()
            .for_each(|(node, volume)| sample(node, &center, volume))
    }
}
