use crate::domain::density::NoDensity;
#[cfg(test)]
pub(crate) mod test;

#[cfg(feature = "gpu")]
mod device;
pub(crate) mod diffusion;
pub mod electrical;
pub mod multiphysics;
pub mod planar;
pub mod solid;
pub mod surface;
pub mod thermal;

use crate::{
    domain::{
        NodalReferenceCoordinates as DomainNodalReferenceCoordinates,
        block::{Items, lumped::ReferenceItems, trimmed_type_name},
    },
    fem::{
        NodalReferenceCoordinates,
        element::{ElementNodalReferenceCoordinates, FiniteElement},
    },
    geometry::mesh::PrimitiveConnectivity,
    math::{Quantity, TensorRank1List, TensorRank1Vec},
    units::Volume,
};
use core::fmt::{self, Debug, Formatter};

pub use solid::density::{Densities, ElementDensities};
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

impl<C, F, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize, R, H>
    ReferenceItems<D> for Block<C, F, G, M, N, P, R, H>
where
    F: FiniteElement<G, M, N, P>,
{
    type Coordinates = ElementNodalReferenceCoordinates<N, D>;
    fn with_reference_coordinates<T>(
        &self,
        item: usize,
        reference_coordinates: &DomainNodalReferenceCoordinates<D>,
        function: impl FnOnce(&ElementNodalReferenceCoordinates<N, D>) -> T,
    ) -> T {
        function(&Self::element_coordinates(
            reference_coordinates,
            &self.connectivity().iter().as_slice()[item],
        ))
    }
    fn lumped_nodes_of(&self, item: usize) -> impl AsRef<[usize]> {
        self.nodes_of(item)
    }
}

impl<C, F, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize>
    From<(
        C,
        PrimitiveConnectivity<M, N>,
        &NodalReferenceCoordinates<D>,
    )> for Block<C, F, G, M, N, P>
where
    F: FiniteElement<G, M, N, P> + From<ElementNodalReferenceCoordinates<N, D>>,
{
    fn from(
        (constitutive_model, connectivity, coordinates): (
            C,
            PrimitiveConnectivity<M, N>,
            &NodalReferenceCoordinates<D>,
        ),
    ) -> Self {
        let elements = connectivity
            .iter()
            .map(|nodes| Self::element_coordinates(coordinates, nodes).into())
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

impl<C, F, const D: usize, const G: usize, const M: usize, const N: usize, const P: usize>
    From<(C, Vec<[usize; N]>, &NodalReferenceCoordinates<D>)> for Block<C, F, G, M, N, P>
where
    F: FiniteElement<G, M, N, P> + From<ElementNodalReferenceCoordinates<N, D>>,
    PrimitiveConnectivity<M, N>: From<Vec<[usize; N]>>,
{
    fn from(
        (constitutive_model, connectivity, coordinates): (
            C,
            Vec<[usize; N]>,
            &NodalReferenceCoordinates<D>,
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
