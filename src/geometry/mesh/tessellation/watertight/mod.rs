#[cfg(test)]
mod test;

mod shell;

use super::{D, NORMALIZED_DIRECTIONS, Tessellation, features::crease_nodes, manifold::Manifold};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinate,
        mesh::differential::jet::vertex_jets,
        oracle::{Projection, SolidOracle, SurfaceOracle, halved_crossing},
    },
    math::{CrossProduct, Quantity, Tensor},
    units::{Length, ReciprocalLength, Volume},
};
use core::ops::Deref;
use std::sync::OnceLock;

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
        Defects {
            boundary_edges: self.mesh().boundary_edges(),
            inward_shells: self.inward_shells(),
            ..self.manifold_defects()
        }
    }
    /// The [`Defects`] that keep this tessellation from being a manifold, closed or not.
    pub(super) fn manifold_defects(&self) -> Defects {
        let mesh = self.mesh();
        let degenerate_faces = mesh.degenerate_faces();
        Defects {
            boundary_edges: Vec::new(),
            non_manifold_edges: mesh.non_manifold_edges(),
            non_manifold_vertices: mesh.non_manifold_vertices(),
            inconsistent_edges: mesh.inconsistent_edges(),
            self_intersections: mesh.self_intersections_without(&degenerate_faces),
            degenerate_faces,
            inward_shells: Vec::new(),
        }
    }
    /// The volume enclosed by the faces, positive when they are oriented outward.
    pub fn enclosed_volume(&self) -> Quantity<Volume> {
        let coordinates = self.mesh().coordinates();
        let mut faces = self.mesh().connectivities().iter().flatten().peekable();
        let Some(origin) = faces.peek().map(|face| &coordinates[face[0]]) else {
            return Quantity::default();
        };
        faces
            .map(|face| {
                let [a, b, c] = [0, 1, 2].map(|node| &coordinates[face[node]] - origin);
                b.cross(c) * a / 6.0
            })
            .sum()
    }
}

/// A tessellation with no [`Defects`], so it bounds a volume.
///
/// This is the only way to query a tessellation as a [`SolidOracle`], because the inside/outside
/// test by ray parity is wrong on a surface that is not closed, manifold and outward oriented.
pub struct Watertight(Manifold, OnceLock<Vec<f64>>);

impl TryFrom<Tessellation> for Watertight {
    type Error = Defects;
    fn try_from(tessellation: Tessellation) -> Result<Self, Defects> {
        let defects = tessellation.defects();
        defects
            .is_empty()
            .then_some(Self(Manifold(tessellation), OnceLock::new()))
            .ok_or(defects)
    }
}

impl Watertight {
    pub fn tessellation(&self) -> &Tessellation {
        &self.0
    }
    pub fn into_inner(self) -> Tessellation {
        self.0.into_inner()
    }
    /// The largest absolute principal curvature at each node, found once, from the nodes around
    /// it. A node of a crease is given the greatest of those of the nodes beside it that are not,
    /// and a node that has none, zero.
    fn curvatures(&self) -> &[f64] {
        self.1.get_or_init(|| {
            let (faces, coordinates) = (self.0.faces(), self.0.mesh().coordinates());
            let jets = vertex_jets(faces, coordinates, &crease_nodes(faces, coordinates));
            let known: Vec<Option<f64>> = jets
                .iter()
                .map(|jet| jet.as_ref().map(|jet| jet.max_abs_curvature().value()))
                .collect();
            let mut beside = vec![0.0_f64; known.len()];
            faces.iter().for_each(|face| {
                face.iter().for_each(|&node| {
                    face.iter()
                        .filter_map(|&other| known[other])
                        .for_each(|curvature| beside[node] = beside[node].max(curvature))
                })
            });
            known
                .iter()
                .zip(&beside)
                .map(|(known, &beside)| known.unwrap_or(beside))
                .collect()
        })
    }
}

impl Deref for Watertight {
    type Target = Manifold;
    fn deref(&self) -> &Manifold {
        &self.0
    }
}

impl From<Watertight> for Manifold {
    fn from(watertight: Watertight) -> Self {
        watertight.0
    }
}

impl TryFrom<Manifold> for Watertight {
    type Error = Defects;
    fn try_from(manifold: Manifold) -> Result<Self, Defects> {
        Self::try_from(manifold.into_inner())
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
    fn curvature(&self, point: &Coordinate<D>) -> Option<Quantity<ReciprocalLength>> {
        let (faces, coordinates) = (self.0.faces(), self.0.mesh().coordinates());
        let (on, face) = self.0.bvh().closest_point(point, coordinates, faces)?;
        let nodes = faces[face];
        let [a, b, c] = nodes.map(|node| &coordinates[node]);
        let (u, v, w) = (b - a, c - a, &on - a);
        let dot =
            |one: &Coordinate<D>, other: &Coordinate<D>| (one.clone() * other.clone()).value();
        let (uu, uv, vv, wu, wv) = (
            dot(&u, &u),
            dot(&u, &v),
            dot(&v, &v),
            dot(&w, &u),
            dot(&w, &v),
        );
        let denominator = uu * vv - uv * uv;
        let weights = if denominator > 0.0 {
            let (second, third) = (
                (vv * wu - uv * wv) / denominator,
                (uu * wv - uv * wu) / denominator,
            );
            [1.0 - second - third, second, third]
        } else {
            [1.0 / 3.0; 3]
        };
        let curvatures = self.curvatures();
        let weights = weights.map(|weight| weight.clamp(0.0, 1.0));
        let total: f64 = weights.iter().sum();
        Some(Quantity::new(
            nodes
                .iter()
                .zip(weights)
                .map(|(&node, weight)| weight * curvatures[node])
                .sum::<f64>()
                / total,
        ))
    }
}

impl SurfaceOracle for Watertight {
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
