#[cfg(test)]
mod test;

use super::{Delaunay, DelaunayError, VolumeCriteria, VolumeReport};
use crate::{
    geometry::{Coordinate, Coordinates, mesh::Mesh, oracle::SolidOracle},
    hash::FxHashMap,
    math::TensorVec,
};
use core::array::from_fn;

/// The number of probes along the longest side of the bounds, which sets how far apart the
/// points on the surface that seed the refinement are.
const PROBES: usize = 8;

impl Delaunay<3> {
    /// The triangulation of the corners of a box around the solid, and of points on its surface,
    /// from which the surface and the inside are refined.
    ///
    /// The bounds are the corners of the smallest box that holds the solid, and must hold all of
    /// it, as the box is the bounds grown by half of the longest side in each direction, so that
    /// the hull is far enough from the surface for facets not to be next to it. The points on
    /// the surface are the nearest to the points of a lattice over the bounds, with a spacing of
    /// an eighth of the longest side, and not nearer to each other than half of that. A part of
    /// the solid that no lattice point is nearest to, which can be one smaller than the spacing,
    /// is not found.
    pub fn seeded(
        solid: &impl SolidOracle,
        bounds: &[Coordinate<3>; 2],
    ) -> Result<Self, DelaunayError> {
        let [low, high] = bounds
            .each_ref()
            .map(|corner| from_fn::<_, 3, _>(|axis| corner[axis].value()));
        let sides: [f64; 3] = from_fn(|axis| high[axis] - low[axis]);
        let longest = sides.into_iter().fold(0.0, f64::max);
        let spacing = longest / PROBES as f64;
        let margin = 0.5 * longest;
        let mut points: Vec<[f64; 3]> = (0..8)
            .map(|corner| {
                from_fn(|axis| {
                    if corner >> axis & 1 == 1 {
                        high[axis] + margin
                    } else {
                        low[axis] - margin
                    }
                })
            })
            .collect();
        let mut kept = FxHashMap::<[i64; 3], Vec<[f64; 3]>>::default();
        let cell = |point: &[f64; 3]| -> [i64; 3] {
            from_fn(|axis| (point[axis] / (0.5 * spacing)).floor() as i64)
        };
        let counts: [usize; 3] = from_fn(|axis| (sides[axis] / spacing).ceil() as usize + 1);
        for index in 0..counts[0] * counts[1] * counts[2] {
            let probe: [f64; 3] = from_fn(|axis| {
                let before: usize = counts[..axis].iter().product();
                let step = (index / before) % counts[axis];
                low[axis] + (step as f64 * spacing).min(sides[axis])
            });
            let Some(projection) = solid.project(&probe.into()) else {
                continue;
            };
            let point: [f64; 3] = from_fn(|axis| projection.point[axis].value());
            let within = (0..3)
                .all(|axis| point[axis] > low[axis] - margin && point[axis] < high[axis] + margin);
            let center = cell(&point);
            let near = (0..27).any(|offset| {
                let neighbor: [i64; 3] = from_fn(|axis| {
                    center[axis] + (offset / 3usize.pow(axis as u32)) as i64 % 3 - 1
                });
                kept.get(&neighbor).is_some_and(|others| {
                    others.iter().any(|other| {
                        (0..3)
                            .map(|axis| (other[axis] - point[axis]).powi(2))
                            .sum::<f64>()
                            .sqrt()
                            < 0.5 * spacing
                    })
                })
            });
            if within && !near {
                kept.entry(center).or_default().push(point);
                points.push(point);
            }
        }
        let mut coordinates = Coordinates::default();
        points
            .iter()
            .for_each(|&point| coordinates.push(point.into()));
        Self::try_from(coordinates)
    }
    /// The tetrahedra inside a solid, as a mesh where node `i` is point `i`, from
    /// [seeding](Self::seeded) the bounds and [refining](Self::refine_volume) to the criteria,
    /// with what the refinement did.
    ///
    /// The boundary of the mesh is the triangles that the surface passes through. It has the
    /// topology of the surface if the points are dense enough against its features, which the
    /// criteria are, and the seed finds all of it. The mesh is empty if the solid is not found.
    ///
    /// The corners of the box around the solid that is seeded are nodes of no element, as for
    /// [`carve`](Self::carve), which [`remove_unused_nodes`](Mesh::remove_unused_nodes) takes out.
    pub fn mesh(
        solid: &impl SolidOracle,
        bounds: &[Coordinate<3>; 2],
        criteria: &VolumeCriteria,
    ) -> Result<(Mesh<3>, VolumeReport), DelaunayError> {
        let mut delaunay = Self::seeded(solid, bounds)?;
        let report = delaunay.refine_volume(solid, criteria);
        Ok((delaunay.carve(solid), report))
    }
}
