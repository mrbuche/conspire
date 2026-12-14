#[cfg(test)]
mod test;

use super::{D, NORMALIZED_DIRECTIONS, Tessellation};
use crate::geometry::{Coordinate, Coordinates};
use core::array::from_fn;

/// The number of cells that the grid is made to have for each face of the surface.
const CELLS_PER_FACE: usize = 64;

/// The fewest and the most cells that the grid is made to have.
const CELLS: (usize, usize) = (1 << 16, 1 << 24);

/// How far from a cell, against its size, a face is for the cell to be taken as touched by it.
const MARGIN: f64 = 1e-4;

const OUTSIDE: u8 = 0;
const INSIDE: u8 = 1;
const MIXED: u8 = 2;
const UNKNOWN: u8 = 3;

/// Whether points are inside the surface, known for those that are in cells that no face is near.
///
/// The cells are cubes in a grid that holds the surface with a cell to spare on every side. A cell
/// that no face is near is entirely inside or entirely outside, so that is found once for each
/// connected set of them, and then known for every point in them. A point beyond the grid is
/// outside.
pub(super) struct Interior {
    low: [f64; D],
    size: f64,
    counts: [usize; D],
    labels: Vec<u8>,
}

impl Interior {
    /// The grid for a surface, which tells nothing if it has no faces or its nodes are not finite.
    pub(super) fn of(surface: &Tessellation) -> Self {
        let (coordinates, faces) = (surface.mesh().coordinates(), surface.faces());
        let (mut low, mut high) = ([f64::INFINITY; D], [f64::NEG_INFINITY; D]);
        faces.iter().flatten().for_each(|&node| {
            (0..D).for_each(|axis| {
                let at = coordinates[node][axis].value();
                low[axis] = low[axis].min(at);
                high[axis] = high[axis].max(at);
            })
        });
        let longest = (0..D)
            .map(|axis| high[axis] - low[axis])
            .fold(0.0, f64::max);
        let wanted = (CELLS_PER_FACE * faces.len()).clamp(CELLS.0, CELLS.1);
        let size = longest / (wanted as f64).cbrt();
        if faces.is_empty() || !longest.is_finite() || size <= 0.0 || !size.is_finite() {
            return Self {
                low,
                size,
                counts: [0; D],
                labels: Vec::new(),
            };
        }
        let origin: [f64; D] = low.map(|at| at - size);
        let counts: [usize; D] =
            from_fn(|axis| ((high[axis] - low[axis]) / size).floor() as usize + 3);
        let mut interior = Self {
            low: origin,
            size,
            counts,
            labels: vec![UNKNOWN; counts.iter().product()],
        };
        interior.touch(coordinates, faces);
        interior.fill(surface);
        interior
    }
    /// Marks the cells that a face is near.
    fn touch(&mut self, coordinates: &Coordinates<D>, faces: &[[usize; 3]]) {
        let margin = MARGIN * self.size;
        faces.iter().for_each(|face| {
            let range: [(usize, usize); D] = from_fn(|axis| {
                let at = face.map(|node| coordinates[node][axis].value());
                let least = at.into_iter().fold(f64::INFINITY, f64::min);
                let most = at.into_iter().fold(f64::NEG_INFINITY, f64::max);
                (
                    self.cell(axis, least - margin).unwrap_or(0),
                    self.cell(axis, most + margin)
                        .unwrap_or(self.counts[axis] - 1),
                )
            });
            (range[2].0..=range[2].1).for_each(|k| {
                (range[1].0..=range[1].1).for_each(|j| {
                    (range[0].0..=range[0].1).for_each(|i| {
                        let at = self.index([i, j, k]);
                        self.labels[at] = MIXED
                    })
                })
            })
        })
    }
    /// Labels each connected set of unmarked cells with whether a point in it is inside, by one ray cast.
    fn fill(&mut self, surface: &Tessellation) {
        let mut stack = Vec::new();
        (0..self.labels.len()).for_each(|seed| {
            if self.labels[seed] == UNKNOWN {
                let [i, j, k] = self.cell_of(seed);
                let center =
                    from_fn(|axis| self.low[axis] + (([i, j, k][axis]) as f64 + 0.5) * self.size)
                        .into();
                let label = if surface.encloses(
                    &center,
                    surface.mesh().coordinates(),
                    surface.faces(),
                    surface.flat_normals(),
                    &NORMALIZED_DIRECTIONS,
                ) {
                    INSIDE
                } else {
                    OUTSIDE
                };
                self.labels[seed] = label;
                stack.push(seed);
                while let Some(at) = stack.pop() {
                    let cell = self.cell_of(at);
                    (0..D).for_each(|axis| {
                        [-1isize, 1].into_iter().for_each(|step| {
                            let next = cell[axis] as isize + step;
                            if (0..self.counts[axis] as isize).contains(&next) {
                                let mut neighbor = cell;
                                neighbor[axis] = next as usize;
                                let neighbor = self.index(neighbor);
                                if self.labels[neighbor] == UNKNOWN {
                                    self.labels[neighbor] = label;
                                    stack.push(neighbor);
                                }
                            }
                        })
                    })
                }
            }
        })
    }
    /// The place in `labels` of the cell with these coordinates.
    fn index(&self, [i, j, k]: [usize; D]) -> usize {
        (k * self.counts[1] + j) * self.counts[0] + i
    }
    /// The coordinates of the cell at this place in `labels`.
    fn cell_of(&self, index: usize) -> [usize; D] {
        let i = index % self.counts[0];
        let j = (index / self.counts[0]) % self.counts[1];
        [i, j, index / (self.counts[0] * self.counts[1])]
    }
    /// The place of a coordinate along an axis among the cells, if it is among them.
    fn cell(&self, axis: usize, at: f64) -> Option<usize> {
        let cell = ((at - self.low[axis]) / self.size).floor();
        (cell >= 0.0 && cell < self.counts[axis] as f64).then_some(cell as usize)
    }
    /// Whether the point is inside, if the grid knows, which it does not near a face or for a point that is not finite.
    pub(super) fn locate(&self, point: &Coordinate<D>) -> Option<bool> {
        if self.labels.is_empty() {
            return None;
        }
        let mut cell = [0; D];
        for axis in 0..D {
            let at = point[axis].value();
            if !at.is_finite() {
                return None;
            }
            match self.cell(axis, at) {
                Some(place) => cell[axis] = place,
                None => return Some(false),
            }
        }
        match self.labels[self.index(cell)] {
            MIXED => None,
            label => Some(label == INSIDE),
        }
    }
}
