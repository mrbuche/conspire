#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod plastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod viscoplastic;

#[cfg(any(feature = "cbm", feature = "fem", feature = "vem"))]
use crate::domain::{
    NodalCoordinates, NodalVelocities, block::Items, element::solid::SolidElement,
};

/// What a block says about the solid elements it holds, from which its solid assembly is derived.
///
/// An item is an element, or whatever else is a [`SolidElement`] of a set of nodes. The laws are
/// written once for every [`SolidItems`], not once for each method of discretization: a block
/// names its constitutive model and its items, and how the coordinates of an item are gathered
/// from the coordinates of the nodes.
#[cfg(any(feature = "cbm", feature = "fem", feature = "vem"))]
pub trait SolidItems
where
    Self: Items,
{
    /// The constitutive model of the block.
    type Model;
    /// The element that is an item of the block.
    type Item: SolidElement;
    /// The constitutive model of the block.
    fn model(&self) -> &Self::Model;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
    /// Calls the function with the coordinates of an item.
    fn with_coordinates<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates<3>,
        function: impl FnOnce(&<Self::Item as SolidElement>::Coordinates) -> T,
    ) -> T;
    /// Calls the function with the coordinates and velocities of an item.
    fn with_coordinates_and_velocities<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates<3>,
        nodal_velocities: &NodalVelocities<3>,
        function: impl FnOnce(
            &<Self::Item as SolidElement>::Coordinates,
            &<Self::Item as SolidElement>::Velocities,
        ) -> T,
    ) -> T;
}
