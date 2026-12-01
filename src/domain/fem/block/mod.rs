#[cfg(test)]
pub(crate) mod test;

mod density;
#[cfg(feature = "gpu")]
mod device;
pub(crate) mod diffusion;
pub mod electrical;
pub mod mass;
pub mod multiphysics;
pub mod solid;
pub mod surface;
pub mod thermal;
mod time_scale;
pub mod volume;

use crate::{
    domain::{
        block::{element::Items, trimmed_type_name},
        parallel::{collect_items, setup_workers},
    },
    fem::{
        NodalReferenceCoordinates,
        element::{
            ElementNodalReferenceCoordinates, FiniteElement,
            planar::PlanarElementNodalReferenceCoordinates,
        },
    },
    geometry::mesh::PrimitiveConnectivity,
    math::{Quantity, TensorRank1List, TensorRank1Vec},
    units::Volume,
};
use core::fmt::{self, Debug, Formatter};

pub use density::{Densities, DensityField, ElementDensities, NoDensity};
pub use thermal::capacity::{ElementHeatCapacities, HeatCapacities, NoHeatCapacity};

pub struct Block<
    C,
    F,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
    R = NoDensity,
    H = NoHeatCapacity,
> {
    constitutive_model: C,
    connectivity: PrimitiveConnectivity<M, N>,
    elements: Vec<F>,
    density: R,
    heat_capacity: H,
}

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H>
    Block<C, F, G, M, N, P, R, H>
where
    F: FiniteElement<G, M, N, P>,
{
    pub(crate) fn constitutive_model(&self) -> &C {
        &self.constitutive_model
    }
    pub(crate) fn connectivity(&self) -> &PrimitiveConnectivity<M, N> {
        &self.connectivity
    }
    pub(crate) fn elements(&self) -> &[F] {
        &self.elements
    }
    pub(crate) fn element_coordinates<const D: usize, I, U>(
        coordinates: &TensorRank1Vec<D, I, U>,
        nodes: &[usize; N],
    ) -> TensorRank1List<D, I, N, U> {
        nodes
            .iter()
            .map(|&node| coordinates[node].clone())
            .collect()
    }
    pub fn volume(&self) -> Quantity<Volume> {
        self.elements().iter().map(|element| element.volume()).sum()
    }
}

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H> Debug
    for Block<C, F, G, M, N, P, R, H>
where
    F: FiniteElement<G, M, N, P>,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Block {{ constitutive model: {}, {} elements }}",
            trimmed_type_name::<C>(),
            self.elements().len()
        )
    }
}

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H> Items
    for Block<C, F, G, M, N, P, R, H>
where
    F: FiniteElement<G, M, N, P>,
{
    fn number_of_items(&self) -> usize {
        self.elements().len()
    }
    fn nodes_of(&self, item: usize) -> &[usize] {
        &self.connectivity().iter().as_slice()[item]
    }
}

impl<C, F, const G: usize, const N: usize, const P: usize>
    From<(
        C,
        PrimitiveConnectivity<3, N>,
        &NodalReferenceCoordinates<3>,
    )> for Block<C, F, G, 3, N, P>
where
    F: FiniteElement<G, 3, N, P> + From<ElementNodalReferenceCoordinates<N>> + Send,
{
    fn from(
        (constitutive_model, connectivity, coordinates): (
            C,
            PrimitiveConnectivity<3, N>,
            &NodalReferenceCoordinates<3>,
        ),
    ) -> Self {
        let nodes = connectivity.iter().as_slice();
        let elements = collect_items(&setup_workers(nodes.len()), nodes.len(), |element| {
            Self::element_coordinates(coordinates, &nodes[element]).into()
        });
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
    From<(C, Vec<[usize; N]>, &NodalReferenceCoordinates<3>)> for Block<C, F, G, 3, N, P>
where
    F: FiniteElement<G, 3, N, P> + From<ElementNodalReferenceCoordinates<N>> + Send,
{
    fn from(
        (constitutive_model, connectivity, coordinates): (
            C,
            Vec<[usize; N]>,
            &NodalReferenceCoordinates<3>,
        ),
    ) -> Self {
        (
            constitutive_model,
            PrimitiveConnectivity::from(connectivity),
            coordinates,
        )
            .into()
    }
}

impl<C, F, const G: usize, const N: usize, const P: usize>
    From<(
        C,
        PrimitiveConnectivity<2, N>,
        &NodalReferenceCoordinates<2>,
    )> for Block<C, F, G, 2, N, P>
where
    F: FiniteElement<G, 2, N, P> + From<PlanarElementNodalReferenceCoordinates<N>> + Send,
{
    fn from(
        (constitutive_model, connectivity, coordinates): (
            C,
            PrimitiveConnectivity<2, N>,
            &NodalReferenceCoordinates<2>,
        ),
    ) -> Self {
        let nodes = connectivity.iter().as_slice();
        let elements = collect_items(&setup_workers(nodes.len()), nodes.len(), |element| {
            Self::element_coordinates(coordinates, &nodes[element]).into()
        });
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
    From<(C, Vec<[usize; N]>, &NodalReferenceCoordinates<2>)> for Block<C, F, G, 2, N, P>
where
    F: FiniteElement<G, 2, N, P> + From<PlanarElementNodalReferenceCoordinates<N>> + Send,
{
    fn from(
        (constitutive_model, connectivity, coordinates): (
            C,
            Vec<[usize; N]>,
            &NodalReferenceCoordinates<2>,
        ),
    ) -> Self {
        (
            constitutive_model,
            PrimitiveConnectivity::from(connectivity),
            coordinates,
        )
            .into()
    }
}
