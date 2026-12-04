use super::Node;
use crate::{
    domain::element::lumped::LumpedElement,
    math::Quantity,
    units::{Density, Mass},
};

pub trait NodalMass {
    fn nodal_mass(&self, density: Quantity<Density>) -> Quantity<Mass>;
}

impl NodalMass for Node {
    fn nodal_mass(&self, density: Quantity<Density>) -> Quantity<Mass> {
        density * self.volume
    }
}

impl LumpedElement<Density> for Node {
    type Coordinates = ();
    type Properties = Quantity<Density>;
    type Lumped = [Quantity<Mass>; 1];
    fn nodal_lumped(&self, &density: &Self::Properties, _: &()) -> Self::Lumped {
        [self.nodal_mass(density)]
    }
}
