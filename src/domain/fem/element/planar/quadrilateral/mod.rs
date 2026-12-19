use crate::fem::element::{Element, planar::Planar, solid::mass::ConsistentMass};

pub type Quadrilateral = Planar<4, 4, 1>;

impl ConsistentMass for Quadrilateral {}

impl ConsistentMass for Element<2, 4, 4, 1> {}
