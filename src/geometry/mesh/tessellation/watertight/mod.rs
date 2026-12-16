#[cfg(test)]
mod test;

mod shell;

use super::{D, NORMALIZED_DIRECTIONS, Tessellation};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinate,
        solid::{Projection, SolidOracle, halved_crossing},
    },
    math::{CrossProduct, Quantity, Tensor},
    units::{Length, Volume},
};
use core::ops::Deref;

/// What keeps a tessellation from bounding a volume that points can be inside or outside of.
#[derive(Debug)]
pub struct Defects {
    /// Edges of a single face, so the surface is open.
    pub boundary_edges: Vec<[usize; 2]>,
    /// Edges shared by more than two faces.
    pub non_manifold_edges: Vec<[usize; 2]>,
    /// Vertices where the faces around them form more than one fan.
    pub non_manifold_vertices: Vec<usize>,
    /// Directed edges traversed twice, where neighbouring faces disagree on orientation.
    pub inconsistent_edges: Vec<[usize; 2]>,
    /// Pairs of faces that cross, overlap or touch anywhere other than shared nodes and edges.
    pub self_intersections: Vec<[usize; 2]>,
    /// Faces whose vertices are collinear.
    pub degenerate_faces: Vec<usize>,
    /// The lowest face of every shell oriented against its nesting, so inward where it should be
    /// outward or the reverse for a cavity.
    pub inward_shells: Vec<usize>,
}

impl From<Defects> for AssertionError {
    fn from(error: Defects) -> Self {
        Self {
            message: format!("{error:?}"),
        }
    }
}

impl Defects {
    pub fn is_empty(&self) -> bool {
        self.boundary_edges.is_empty()
            && self.non_manifold_edges.is_empty()
            && self.non_manifold_vertices.is_empty()
            && self.inconsistent_edges.is_empty()
            && self.self_intersections.is_empty()
            && self.degenerate_faces.is_empty()
            && self.inward_shells.is_empty()
    }
}

impl Tessellation {
    /// Everything that keeps this tessellation from being closed, manifold, non-self-intersecting
    /// and outward oriented, which inside/outside queries by ray parity rely on.
    pub fn defects(&self) -> Defects {
        let mesh = self.mesh();
        let degenerate_faces = mesh.degenerate_faces();
        Defects {
            boundary_edges: mesh.boundary_edges(),
            non_manifold_edges: mesh.non_manifold_edges(),
            non_manifold_vertices: mesh.non_manifold_vertices(),
            inconsistent_edges: mesh.inconsistent_edges(),
            self_intersections: mesh.self_intersections_without(&degenerate_faces),
            degenerate_faces,
            inward_shells: self.inward_shells(),
        }
    }
    /// The volume enclosed by the faces, positive when they are oriented outward.
    pub fn enclosed_volume(&self) -> Quantity<Volume> {
        let coordinates = self.mesh().coordinates();
        self.mesh()
            .connectivities()
            .iter()
            .flatten()
            .map(|face| {
                coordinates[face[1]].cross(&coordinates[face[2]]) * &coordinates[face[0]] / 6.0
            })
            .sum()
    }
}

/// A tessellation with no [`Defects`], so it bounds a volume.
///
/// This is the only way to query a tessellation as a [`SolidOracle`], because the inside/outside
/// test by ray parity is wrong on a surface that is not closed, manifold and outward oriented.
pub struct Watertight(Tessellation);

impl Watertight {
    #[allow(clippy::result_large_err)]
    pub fn new(tessellation: Tessellation) -> Result<Self, Defects> {
        let defects = tessellation.defects();
        defects
            .is_empty()
            .then_some(Self(tessellation))
            .ok_or(defects)
    }
    pub fn tessellation(&self) -> &Tessellation {
        &self.0
    }
    pub fn into_inner(self) -> Tessellation {
        self.0
    }
}

impl Deref for Watertight {
    type Target = Tessellation;
    fn deref(&self) -> &Tessellation {
        &self.0
    }
}

impl SolidOracle for Watertight {
    fn signed_distance(&self, point: &Coordinate<D>) -> Quantity<Length> {
        let distance = self
            .project(point)
            .map_or(Quantity::new(f64::INFINITY), |projection| {
                (&projection.point - point).norm()
            });
        if self.inside(point) {
            -distance
        } else {
            distance
        }
    }
    fn inside(&self, point: &Coordinate<D>) -> bool {
        self.0.interior().locate(point).unwrap_or_else(|| {
            self.0.encloses(
                point,
                self.0.mesh().coordinates(),
                self.0.faces(),
                self.0.flat_normals(),
                &NORMALIZED_DIRECTIONS,
            )
        })
    }
    fn crossing(
        &self,
        inside: &Coordinate<D>,
        outside: &Coordinate<D>,
        resolution: Quantity<Length>,
    ) -> Coordinate<D> {
        let along = outside - inside;
        let ray = (inside.clone(), along.clone()).into();
        self.0
            .bvh()
            .intersect(&ray, self.0.mesh().coordinates(), self.0.faces())
            .filter(|hit| hit.distance() <= along.norm())
            .map_or_else(
                || halved_crossing(self, inside, outside, resolution),
                |hit| inside + along.normalized() * hit.distance(),
            )
    }
    fn project(&self, point: &Coordinate<D>) -> Option<Projection> {
        self.0
            .bvh()
            .closest_point(point, self.0.mesh().coordinates(), self.0.faces())
            .map(|(point, face)| Projection {
                point,
                normal: self.0.flat_normals()[face].normalized(),
                exact: true,
            })
    }
}
