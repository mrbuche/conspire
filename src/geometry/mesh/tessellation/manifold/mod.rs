#[cfg(test)]
mod test;

use super::{Tessellation, watertight::Defects};
use core::ops::Deref;

/// A tessellation whose faces form a consistently oriented manifold that does not intersect
/// itself, with or without a boundary.
///
/// A closed one with its shells oriented by their nesting is [`Watertight`](super::watertight::Watertight),
/// which is what it takes to tell the inside from the outside.
pub struct Manifold(pub(super) Tessellation);

impl TryFrom<Tessellation> for Manifold {
    type Error = Defects;
    /// The [`Defects`] given on failure are those that keep the surface from being a manifold, so
    /// none of them are boundary edges or inward shells.
    fn try_from(tessellation: Tessellation) -> Result<Self, Defects> {
        let defects = tessellation.manifold_defects();
        defects
            .is_empty()
            .then_some(Self(tessellation))
            .ok_or(defects)
    }
}

impl Manifold {
    pub fn tessellation(&self) -> &Tessellation {
        &self.0
    }
    pub fn into_inner(self) -> Tessellation {
        self.0
    }
}

impl Deref for Manifold {
    type Target = Tessellation;
    fn deref(&self) -> &Tessellation {
        &self.0
    }
}
