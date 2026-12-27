#[cfg(test)]
mod test;

// Only the tests use the curves and arcs until points are projected onto them.
#[cfg(test)]
mod arc;
#[cfg(test)]
mod curve;
mod surface;

pub use surface::Surface;

use crate::{
    geometry::Coordinate,
    math::{Quantity, Scalar},
    units::Length,
};

/// How close, as a fraction of the size of a solid, what is taken as coincident is.
const TOLERANCE: Scalar = 1.0e-9;

/// A solid as booleans of the insides of surfaces.
pub enum HalfSpaces {
    /// The inside of a surface.
    Inside(Surface),
    /// The outside of a surface.
    Outside(Surface),
    /// What is in any of the parts.
    Union(Vec<HalfSpaces>),
    /// What is in all of the parts.
    Intersection(Vec<HalfSpaces>),
}

impl HalfSpaces {
    /// Everything that is not in this, by De Morgan's laws.
    pub fn complement(self) -> Self {
        let each = |parts: Vec<Self>| parts.into_iter().map(Self::complement).collect();
        match self {
            Self::Inside(surface) => Self::Outside(surface),
            Self::Outside(surface) => Self::Inside(surface),
            Self::Union(parts) => Self::Intersection(each(parts)),
            Self::Intersection(parts) => Self::Union(each(parts)),
        }
    }
}

/// A solid that is booleans of the insides of surfaces.
pub trait ToHalfSpaces {
    /// The solid as such, which fails for one with a part that is not.
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str>;
}

/// The tree of a solid over its surfaces, each of which is named once.
enum Tree {
    /// The inside of a surface, or its outside if flipped.
    Side(usize, bool),
    /// What is in any of the trees.
    Union(Vec<Tree>),
    /// What is in all of the trees.
    Intersection(Vec<Tree>),
}

impl Tree {
    fn contains(&self, inside: &[bool]) -> bool {
        match self {
            Self::Side(surface, flipped) => inside[*surface] != *flipped,
            Self::Union(trees) => trees.iter().any(|tree| tree.contains(inside)),
            Self::Intersection(trees) => trees.iter().all(|tree| tree.contains(inside)),
        }
    }
}

/// The boundary of a solid made of primitives, from the surfaces they are made of and which side
/// of each is in the solid.
pub struct Boundary {
    surfaces: Vec<Surface>,
    tree: Tree,
    tolerance: Quantity<Length>,
}

impl Boundary {
    /// The boundary of the solid, where surfaces that coincide are one.
    pub fn new(solid: &impl ToHalfSpaces) -> Result<Self, &'static str> {
        let half_spaces = solid.to_half_spaces()?;
        let tolerance = size(&half_spaces) * TOLERANCE;
        let mut surfaces = Vec::new();
        let tree = plant(half_spaces, &mut surfaces, tolerance);
        Ok(Self {
            surfaces,
            tree,
            tolerance,
        })
    }
    /// Whether the point is on the boundary, which is where the sides of the surfaces it is on
    /// make the difference between inside and outside the solid.
    ///
    /// This is not where the signed distance of a boolean is zero, which is also so on a wall
    /// between two parts of a solid. Where surfaces touch without crossing, sides that no point
    /// near has are counted.
    pub fn on_boundary(&self, point: &Coordinate<3>) -> bool {
        let mut on = Vec::new();
        let mut inside = self
            .surfaces
            .iter()
            .enumerate()
            .map(|(index, surface)| {
                let distance = surface.distance(point);
                if distance.abs() <= self.tolerance {
                    on.push(index);
                }
                distance < Quantity::default()
            })
            .collect::<Vec<_>>();
        let mut contains = |sides: usize| {
            on.iter()
                .enumerate()
                .for_each(|(bit, &surface)| inside[surface] = sides & (1 << bit) != 0);
            self.tree.contains(&inside)
        };
        let first = contains(0);
        (1..1 << on.len()).any(|sides| contains(sides) != first)
    }
}

/// The size of the largest of the surfaces.
fn size(half_spaces: &HalfSpaces) -> Quantity<Length> {
    match half_spaces {
        HalfSpaces::Inside(surface) | HalfSpaces::Outside(surface) => surface.size(),
        HalfSpaces::Union(inner) | HalfSpaces::Intersection(inner) => inner
            .iter()
            .map(size)
            .fold(Quantity::default(), Quantity::max),
    }
}

/// The tree of the solid, adding to the surfaces those that are not among them yet.
fn plant(
    half_spaces: HalfSpaces,
    surfaces: &mut Vec<Surface>,
    tolerance: Quantity<Length>,
) -> Tree {
    let mut each = |parts: Vec<HalfSpaces>| {
        parts
            .into_iter()
            .map(|part| plant(part, surfaces, tolerance))
            .collect()
    };
    match half_spaces {
        HalfSpaces::Union(parts) => Tree::Union(each(parts)),
        HalfSpaces::Intersection(parts) => Tree::Intersection(each(parts)),
        HalfSpaces::Inside(surface) => side(surface, false, surfaces, tolerance),
        HalfSpaces::Outside(surface) => side(surface, true, surfaces, tolerance),
    }
}

/// The side of the surface, which is added to the surfaces if it is not among them yet.
fn side(
    surface: Surface,
    outside: bool,
    surfaces: &mut Vec<Surface>,
    tolerance: Quantity<Length>,
) -> Tree {
    match surfaces.iter().enumerate().find_map(|(index, other)| {
        other
            .coincides(&surface, tolerance)
            .map(|flipped| (index, flipped))
    }) {
        Some((index, flipped)) => Tree::Side(index, flipped != outside),
        None => {
            surfaces.push(surface);
            Tree::Side(surfaces.len() - 1, outside)
        }
    }
}
