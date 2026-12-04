use crate::{
    domain::element::lumped::VolumeElement,
    fem::element::{
        Element, ElementNodalReferenceCoordinates, FiniteElement, stabilized::StabilizedElement,
    },
    math::{Quantity, Tensor},
    mechanics::ReferenceCoordinate,
    units::Volume,
};

fn for_each_sample<E, const G: usize, const N: usize>(
    element: &E,
    reference_coordinates: &ElementNodalReferenceCoordinates<N>,
    sample: &mut impl FnMut(usize, &ReferenceCoordinate, Quantity<Volume>),
) where
    E: FiniteElement<G, 3, N, N>,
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

impl<const G: usize, const N: usize, const O: usize> VolumeElement for Element<3, G, N, O>
where
    Self: FiniteElement<G, 3, N, N>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N>;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate, Quantity<Volume>),
    ) {
        for_each_sample(self, reference_coordinates, sample)
    }
}

impl<const N: usize> VolumeElement for StabilizedElement<N>
where
    Self: FiniteElement<1, 3, N, N>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N>;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate, Quantity<Volume>),
    ) {
        for_each_sample(self, reference_coordinates, sample)
    }
}
