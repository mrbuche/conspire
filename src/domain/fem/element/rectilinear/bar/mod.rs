use crate::fem::element::Element;

/// A bar, the linear element along a line with two nodes, which is the one-dimensional element.
pub type Bar = Element<1, 1, 2, 1>;
