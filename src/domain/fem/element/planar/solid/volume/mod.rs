use crate::{
    domain::item::lumped::VolumeItem,
    fem::element::{Element, planar::Planar},
    math::Quantity,
    mechanics::ReferenceCoordinate,
    units::Volume,
};

impl<const G: usize, const N: usize, const O: usize> VolumeItem<2> for Planar<G, N, O>
where
    Element<2, G, N, O>: VolumeItem<2>,
{
    type Coordinates = <Element<2, G, N, O> as VolumeItem<2>>::Coordinates;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<2>, Quantity<Volume>),
    ) {
        self.element.for_each_sample(reference_coordinates, sample)
    }
}
