use crate::fem::element::{Element, solid::mass::ConsistentMass};

pub type Quadrilateral = Element<2, 4, 4, 1>;

impl ConsistentMass for Quadrilateral {}
