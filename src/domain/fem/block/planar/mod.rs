mod multiphysics;

use crate::{
    domain::block::thickness::ThicknessItems,
    fem::{
        NodalReferenceCoordinates,
        block::{Block, NoDensity, NoHeatCapacity},
        element::{
            FiniteElement,
            planar::{Planar, PlanarElementNodalReferenceCoordinates},
            solid::averaged::jacobian::AveragedJacobianElement,
        },
    },
    geometry::mesh::PrimitiveConnectivity,
    math::Quantity,
    units::Length,
};

use core::fmt::Debug;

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

impl<C, const G: usize, const N: usize, const O: usize, const P: usize, R, H> ThicknessItems
    for Block<C, Planar<G, N, O>, G, M, N, P, R, H>
where
    Planar<G, N, O>: FiniteElement<G, M, N, P>,
{
    fn thickness_of(&self, item: usize) -> Quantity<Length> {
        self.elements()[item].thickness()
    }
}

impl<C, A, const G: usize, const N: usize, const O: usize, const P: usize, R, H> ThicknessItems
    for Block<C, AveragedJacobianElement<Planar<G, N, O>, A>, G, M, N, P, R, H>
where
    Planar<G, N, O>: FiniteElement<G, M, N, P>,
    A: Clone + Debug,
{
    fn thickness_of(&self, item: usize) -> Quantity<Length> {
        self.elements()[item].element().thickness()
    }
}
