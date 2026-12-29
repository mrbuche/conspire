#[cfg(test)]
mod test;

mod arc;
mod curve;
mod project;
mod surface;

pub use surface::Surface;

use crate::{
    geometry::{Coordinate, Direction},
    math::{CrossProduct, Quantity, Scalar, Tensor},
    units::{Angle, Length},
};
use arc::Arcs;
use core::f64::consts::TAU;
use curve::frame;

/// How close, as a fraction of the size of a solid, what is taken as coincident is.
const TOLERANCE: Scalar = 1.0e-9;

/// The least tolerance, as a multiple of the spacing of the numbers where the solid is.
const ROUNDING: Scalar = 16.0;

/// How far, as a fraction of the size of a solid, from a point on several surfaces its faces are
/// looked for, which is far enough for surfaces that touch there to have come apart.
const STEP: Scalar = 3.0e-4;

/// In how many directions along a surface a face is looked for.
const DIRECTIONS: usize = 16;

/// A solid as booleans of the insides of surfaces.
#[derive(Clone)]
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
    /// The same booleans, of surfaces that are each checked to be one.
    fn checked(self) -> Result<Self, &'static str> {
        let each = |parts: Vec<Self>| {
            parts
                .into_iter()
                .map(Self::checked)
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(match self {
            Self::Inside(surface) => Self::Inside(surface.checked()?),
            Self::Outside(surface) => Self::Outside(surface.checked()?),
            Self::Union(parts) => Self::Union(each(parts)?),
            Self::Intersection(parts) => Self::Intersection(each(parts)?),
        })
    }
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

impl ToHalfSpaces for HalfSpaces {
    fn to_half_spaces(&self) -> Result<HalfSpaces, &'static str> {
        Ok(self.clone())
    }
}

/// The tree of a solid over its surfaces, each of which is named once.
#[derive(Clone)]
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
    /// The surfaces of the solid, with those that coincide as one.
    surfaces: Vec<Surface>,
    /// The booleans of the solid, over the sides of the surfaces.
    tree: Tree,
    /// The distance within which a point is on a surface.
    tolerance: Quantity<Length>,
    /// The size of what the surfaces are measured with.
    size: Quantity<Length>,
    /// The middle of the places of the surfaces.
    middle: Coordinate<3>,
    /// The edges and faces of the boundary.
    arcs: Arcs,
}

impl Boundary {
    /// The boundary of the solid, where surfaces that coincide are one.
    ///
    /// The solid is to be bounded, as edges that run without end are left out.
    pub fn new(solid: &impl ToHalfSpaces) -> Result<Self, &'static str> {
        let half_spaces = solid.to_half_spaces()?.checked()?;
        let (middle, size, reach) = extent(&half_spaces);
        if size <= Quantity::default() {
            return Err("a boundary needs surfaces that give it a size, as one plane does not");
        }
        let tolerance = (size * TOLERANCE).max(reach * (ROUNDING * Scalar::EPSILON));
        let mut surfaces = Vec::new();
        let tree = plant(half_spaces, &mut surfaces, tolerance);
        let mut boundary = Self {
            surfaces,
            tree,
            tolerance,
            size,
            middle,
            arcs: Arcs::default(),
        };
        boundary.arcs = boundary.arcs();
        Ok(boundary)
    }
    /// Whether the point is on the boundary, which is where it is on a face of the solid or on
    /// the edge of one.
    ///
    /// This is not where the signed distance of a boolean is zero, which is also so on a wall
    /// between two parts of a solid.
    pub fn on_boundary(&self, point: &Coordinate<3>) -> bool {
        !self.faces_at(point).is_empty()
    }
    /// The surfaces through the point that have a face of the solid at it, and for each the sign
    /// that turns its normal out of the solid.
    ///
    /// Where the surfaces through the point cross cleanly, every choice of their sides is somewhere
    /// near, and the choices tell. Where they do not, they may touch without crossing, and it is
    /// told from points a short way off along each of them.
    fn faces_at(&self, point: &Coordinate<3>) -> Vec<(usize, Scalar)> {
        let through = self.through(point);
        if self.independent(point, &through) {
            through
                .iter()
                .flat_map(|&index| {
                    self.signs(point, &through, index)
                        .into_iter()
                        .flatten()
                        .map(move |sign| (index, sign))
                })
                .collect()
        } else {
            let found = through
                .iter()
                .filter_map(|&index| self.nearby(point, index).map(|sign| (index, sign)))
                .collect::<Vec<_>>();
            if !found.is_empty() {
                return found;
            }
            through
                .iter()
                .filter_map(|&index| self.sheet(point, index).map(|sign| (index, sign)))
                .collect()
        }
    }
    /// Whether the normals at the point of the surfaces through it are linearly independent.
    fn independent(&self, point: &Coordinate<3>, through: &[usize]) -> bool {
        let normal = |index: usize| self.surfaces[index].normal(point);
        let bending = through
            .iter()
            .map(|&index| self.surfaces[index].curvature())
            .sum::<Quantity<_>>();
        let least = TOLERANCE
            .max((self.tolerance * bending * 8.0).value())
            .sqrt();
        match *through {
            [] | [_] => true,
            [a, b] => normal(a).cross(&normal(b)).norm().value() > least,
            [a, b, c] => (normal(a) * normal(b).cross(&normal(c))).abs().value() > least,
            _ => false,
        }
    }
    /// The signs that turn the normal of a surface out of the solid, for the sides of the others
    /// through the point, of which both are had where the solid is on both of its sides.
    fn signs(&self, point: &Coordinate<3>, through: &[usize], index: usize) -> [Option<Scalar>; 2] {
        let mut inside = self.sides(point);
        let (mut within, mut without) = (false, false);
        let own = through.iter().position(|&surface| surface == index);
        let others =
            (0..1 << through.len()).filter(|sides| own.is_none_or(|bit| sides & (1 << bit) == 0));
        others.for_each(|sides| {
            through
                .iter()
                .enumerate()
                .for_each(|(bit, &surface)| inside[surface] = sides & (1 << bit) != 0);
            inside[index] = true;
            let first = self.tree.contains(&inside);
            inside[index] = false;
            let second = self.tree.contains(&inside);
            within |= first && !second;
            without |= second && !first;
        });
        [within.then_some(1.0), without.then_some(-1.0)]
    }
    /// The sign of a face of the surface found a short way off from the point along it.
    fn nearby(&self, point: &Coordinate<3>, index: usize) -> Option<Scalar> {
        let surface = &self.surfaces[index];
        let [first, second] = frame(&surface.normal(point));
        (0..DIRECTIONS).find_map(|turn| {
            let angle = Angle::radians(TAU * turn as Scalar / DIRECTIONS as Scalar);
            let toward = &first * angle.cos() + &second * angle.sin();
            let near = surface.foot(&(point + toward * (self.size * STEP)), self.tolerance);
            (self.through(&near) == [index])
                .then(|| self.face(&near, index))
                .flatten()
        })
    }
    /// The sign of a face where the surface and others are within the tolerance of each other for
    /// too far to step clear of any of them, so that they are one sheet, told from either side.
    fn sheet(&self, point: &Coordinate<3>, index: usize) -> Option<Scalar> {
        let off = self.surfaces[index].normal(point) * (self.tolerance * 4.0);
        match (
            self.contains(&(point - &off)),
            self.contains(&(point + off)),
        ) {
            (true, false) => Some(1.0),
            (false, true) => Some(-1.0),
            _ => None,
        }
    }
    /// The sign that turns the normal of the only surface through the point out of the solid, or
    /// nothing if the solid is the same on both of its sides.
    fn face(&self, point: &Coordinate<3>, index: usize) -> Option<Scalar> {
        self.signs(point, &[index], index)
            .into_iter()
            .flatten()
            .next()
    }
    /// Whether the point is inside of each surface.
    fn sides(&self, point: &Coordinate<3>) -> Vec<bool> {
        self.surfaces
            .iter()
            .map(|surface| surface.distance(point) < Quantity::default())
            .collect()
    }
    /// Whether a point that is not on the boundary is in the solid.
    fn contains(&self, point: &Coordinate<3>) -> bool {
        let off = Direction::const_from([0.48, 0.6, 0.64]) * (self.tolerance * 0.5);
        self.tree.contains(&self.sides(&(point + off)))
    }
    /// The surfaces that the point is on.
    fn through(&self, point: &Coordinate<3>) -> Vec<usize> {
        self.surfaces
            .iter()
            .enumerate()
            .filter(|(_, surface)| surface.distance(point).abs() <= self.tolerance)
            .map(|(index, _)| index)
            .collect()
    }
}

/// The middle of the places of the surfaces of the solid, its size across them, wherever it is,
/// and how far from the origin its coordinates reach.
fn extent(half_spaces: &HalfSpaces) -> (Coordinate<3>, Quantity<Length>, Quantity<Length>) {
    let mut anchors = Vec::new();
    gather(half_spaces, &mut anchors);
    let middle = anchors
        .iter()
        .fold(Coordinate::default(), |sum, (place, _)| sum + *place)
        / anchors.len().max(1) as Scalar;
    let (size, reach) = anchors.into_iter().fold(
        (Quantity::default(), Quantity::default()),
        |(size, reach), (place, radius)| {
            (
                size.max((place - &middle).norm() + radius),
                reach.max(place.norm() + radius),
            )
        },
    );
    (middle, size, reach)
}

/// Adds the place of each surface of the solid to the others.
fn gather<'a>(
    half_spaces: &'a HalfSpaces,
    anchors: &mut Vec<(&'a Coordinate<3>, Quantity<Length>)>,
) {
    match half_spaces {
        HalfSpaces::Inside(surface) | HalfSpaces::Outside(surface) => {
            anchors.push(surface.anchor())
        }
        HalfSpaces::Union(inner) | HalfSpaces::Intersection(inner) => {
            inner.iter().for_each(|part| gather(part, anchors))
        }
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
