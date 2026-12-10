#[cfg(test)]
pub(crate) mod test;

pub mod curvature;

use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::{
            Tessellation, Watertight,
            differential::sizing::{Creases, Unresolved, sizing_field},
        },
        ntree::{node::cell::Cell, sizing::curvature::CurvatureSizing},
    },
    math::{Quantity, Scalar, Tensor, TensorVec},
    units::Length,
};
use core::{array::from_fn, f64::consts::FRAC_PI_4};

const D: usize = 3;

pub(crate) fn root_margin(margin: Scalar) -> Result<Scalar, &'static str> {
    if margin.is_nan() || margin <= 0.0 {
        Err("the margin of the root must be positive")
    } else {
        Ok(margin)
    }
}

pub struct Sizing<'a> {
    pub(crate) center: Coordinate<D>,
    pub(crate) coordinates: &'a Coordinates<D>,
    pub(crate) elements: Vec<&'a [usize]>,
    pub(crate) levels: u32,
    pub(crate) min_length: Quantity<Length>,
    pub(crate) scales: Vec<Scalar>,
    pub(crate) targets: Vec<Quantity<Length>>,
}

impl<'a> Sizing<'a> {
    pub(crate) fn fits<T: Cell>(&self) -> bool {
        1_usize
            .checked_shl(self.levels)
            .and_then(T::length)
            .is_some()
    }
    pub fn levels(&self) -> u32 {
        self.levels
    }
    pub fn new(
        watertight: &'a Watertight,
        scale: Scalar,
        curvature: CurvatureSizing,
        margin: Scalar,
    ) -> Self {
        let tessellation = watertight.tessellation();
        let scales = vec![
            scale;
            tessellation
                .mesh()
                .connectivities()
                .iter()
                .flatten()
                .count()
        ];
        Self::of(tessellation, scales, curvature, margin)
    }
    pub(crate) fn of(
        tessellation: &'a Tessellation,
        scales: Vec<Scalar>,
        curvature: CurvatureSizing,
        margin: Scalar,
    ) -> Self {
        let CurvatureSizing {
            tolerance,
            gradation,
            floor_fraction,
            thickness_floor,
        } = curvature;
        let mut sdf = tessellation.shape_diameter_function(FRAC_PI_4, 3, 10);
        if let Some(floor) = thickness_floor {
            sdf.iter_mut()
                .filter(|value| **value > Quantity::default())
                .for_each(|value| *value = value.max(floor))
        }
        let coordinates = tessellation.mesh().coordinates();
        if coordinates.is_empty() {
            return Self {
                center: Coordinate::const_from([0.0; D]),
                coordinates,
                elements: Vec::new(),
                levels: 0,
                min_length: Quantity::new(1.0),
                scales: Vec::new(),
                targets: Vec::new(),
            };
        }
        let mut min_coord = [Quantity::<Length>::new(Scalar::INFINITY); D];
        let mut max_coord = [Quantity::<Length>::new(Scalar::NEG_INFINITY); D];
        for point in coordinates {
            for ax in 0..D {
                min_coord[ax] = min_coord[ax].min(point[ax]);
                max_coord[ax] = max_coord[ax].max(point[ax]);
            }
        }
        let max_extent = (0..D)
            .map(|ax| max_coord[ax] - min_coord[ax])
            .fold(Quantity::default(), Quantity::max);
        let elements: Vec<&[usize]> = tessellation
            .mesh()
            .connectivities()
            .iter()
            .flatten()
            .collect();
        let mut node_scales: Vec<Scalar> = vec![0.0; coordinates.len()];
        elements.iter().zip(&scales).for_each(|(element, &scale)| {
            element
                .iter()
                .for_each(|&node| node_scales[node] = node_scales[node].max(scale))
        });
        let thickness_length = sdf
            .iter()
            .zip(&node_scales)
            .filter(|&(&value, _)| value > Quantity::default())
            .map(|(&value, &scale)| value / scale)
            .fold(Quantity::new(Scalar::INFINITY), Quantity::min);
        let triangles: Vec<[usize; 3]> = elements
            .iter()
            .map(|element| from_fn(|i| element[i]))
            .collect();
        let curvature = match tolerance {
            Some(tolerance) => sizing_field(
                &triangles,
                coordinates,
                tolerance,
                max_extent * floor_fraction,
                max_extent,
                gradation,
                Unresolved::Radius,
                Creases::Excluded,
            ),
            None => vec![max_extent; coordinates.len()],
        };
        let min_curvature = curvature
            .iter()
            .copied()
            .fold(Quantity::new(Scalar::INFINITY), Quantity::min);
        let thickness_length = if thickness_length.value().is_finite() {
            thickness_length
        } else {
            max_extent
        };
        let finest = thickness_length.min(min_curvature);
        let zero = Quantity::default();
        let root = max_extent * (1.0 + margin);
        let (levels, min_length) = if max_extent <= zero || finest <= zero {
            (0u32, finest)
        } else {
            let levels = (root / finest)
                .log2()
                .ceil()
                .max(Quantity::default())
                .value() as u32;
            (levels, root / (2.0 as Scalar).powi(levels as i32))
        };
        let targets: Vec<Quantity<Length>> = elements
            .iter()
            .zip(&scales)
            .map(|(element, &scale)| {
                let thickness = sdf[element[0]].min(sdf[element[1]]).min(sdf[element[2]]);
                let feature = curvature[element[0]]
                    .min(curvature[element[1]])
                    .min(curvature[element[2]])
                    * scale;
                thickness.min(feature)
            })
            .collect();
        Self {
            center: Coordinate::<D>::from(from_fn::<_, D, _>(|ax| {
                (min_coord[ax] + max_coord[ax]) / 2.0
            })),
            coordinates,
            elements,
            levels,
            min_length,
            scales,
            targets,
        }
    }
}
