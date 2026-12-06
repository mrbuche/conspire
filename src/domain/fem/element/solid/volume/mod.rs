use crate::{
    domain::item::lumped::VolumeItem,
    fem::element::{
        Element, ElementNodalReferenceCoordinates, FiniteElement, stabilized::StabilizedElement,
    },
    math::{Quantity, Tensor},
    mechanics::ReferenceCoordinate,
    units::Volume,
};

fn for_each_sample<E, const D: usize, const G: usize, const N: usize>(
    element: &E,
    reference_coordinates: &ElementNodalReferenceCoordinates<N, D>,
    sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
) where
    E: FiniteElement<G, D, N, N>,
{
    let shape_functions = E::shape_functions_at_integration_points();
    element
        .integration_weights()
        .iter()
        .zip(&shape_functions)
        .for_each(|(&weight, shape_functions)| {
            let position = reference_coordinates
                .iter()
                .zip(shape_functions.iter())
                .map(|(coordinate, &shape_function)| coordinate * shape_function)
                .sum();
            shape_functions
                .iter()
                .enumerate()
                .for_each(|(node, &shape_function)| {
                    sample(node, &position, weight * shape_function)
                })
        })
}

impl<const D: usize, const G: usize, const N: usize, const O: usize> VolumeItem<D>
    for Element<D, G, N, O>
where
    Self: FiniteElement<G, D, N, N>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N, D>;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    ) {
        for_each_sample(self, reference_coordinates, sample)
    }
}

impl<const D: usize, const N: usize> VolumeItem<D> for StabilizedElement<N>
where
    Self: FiniteElement<1, D, N, N>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N, D>;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    ) {
        for_each_sample(self, reference_coordinates, sample)
    }
}
