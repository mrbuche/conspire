mod multiphysics;

use crate::{
    fem::{
        NodalReferenceCoordinates,
        block::{Block, NoDensity, NoHeatCapacity},
        element::planar::PlanarElementNodalReferenceCoordinates,
    },
    geometry::mesh::PrimitiveConnectivity,
    math::Quantity,
    units::Length,
};

const M: usize = 2;

impl<C, F, const G: usize, const N: usize, const P: usize>
    From<(
        C,
        PrimitiveConnectivity<M, N>,
        &NodalReferenceCoordinates<2>,
        Quantity<Length>,
    )> for Block<C, F, G, M, N, P>
where
    F: From<(PlanarElementNodalReferenceCoordinates<N>, Quantity<Length>)>,
{
    fn from(
        (constitutive_model, connectivity, coordinates, thickness): (
            C,
            PrimitiveConnectivity<M, N>,
            &NodalReferenceCoordinates<2>,
            Quantity<Length>,
        ),
    ) -> Self {
        let elements = connectivity
            .iter()
            .map(|nodes| {
                (
                    nodes
                        .iter()
                        .map(|&node| coordinates[node].clone())
                        .collect(),
                    thickness,
                )
                    .into()
            })
            .collect();
        Self {
            constitutive_model,
            connectivity,
            elements,
            density: NoDensity,
            heat_capacity: NoHeatCapacity,
        }
    }
}

impl<C, F, const G: usize, const N: usize, const P: usize>
    From<(
        C,
        Vec<[usize; N]>,
        &NodalReferenceCoordinates<2>,
        Quantity<Length>,
    )> for Block<C, F, G, M, N, P>
where
    F: From<(PlanarElementNodalReferenceCoordinates<N>, Quantity<Length>)>,
{
    fn from(
        (constitutive_model, connectivity, coordinates, thickness): (
            C,
            Vec<[usize; N]>,
            &NodalReferenceCoordinates<2>,
            Quantity<Length>,
        ),
    ) -> Self {
        (
            constitutive_model,
            PrimitiveConnectivity::from(connectivity),
            coordinates,
            thickness,
        )
            .into()
    }
}
