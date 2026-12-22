#[cfg(test)]
mod test;

use crate::{
    geometry::{
        Coordinates,
        mesh::{
            Mesh,
            simplex::{ShapeGradient, Simplex},
        },
    },
    math::{FxHashMap, Quantity, Tensor, Vector, sparse::SparseSolver},
    units::Length,
};

type Entries = FxHashMap<(usize, usize), f64>;

const NOT_SIMPLICIAL: &str = "geodesic distances require a triangular or tetrahedral mesh";

fn add(entries: &mut Entries, i: usize, j: usize, value: f64) {
    *entries.entry((i, j)).or_insert(0.0) += value;
}

fn solve(
    solver: &SparseSolver,
    value: impl Fn(usize, usize) -> f64,
    b: &Vector,
) -> Result<Vector, &'static str> {
    solver
        .solve(value, b)
        .map_err(|_| "geodesic linear solve failed")
}

fn heat<const D: usize, const N: usize>(
    coordinates: &Coordinates<D>,
    source: usize,
    simplices: &[Simplex<D, N>],
) -> Result<Vec<(usize, Quantity<Length>)>, &'static str> {
    let mut nodes: Vec<usize> = simplices.iter().flat_map(|s| s.nodes).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let source = nodes
        .binary_search(&source)
        .map_err(|_| "source node is not in the elements")?;
    let local = |node: usize| nodes.binary_search(&node).expect("node in elements");
    let n = nodes.len();
    let mut stiffness = Entries::default();
    let mut mass = Vector::zero(n);
    let mut length = Quantity::<Length>::new(0.0);
    simplices.iter().for_each(|simplex| {
        let ids = simplex.nodes.map(local);
        let corners = || ids.iter().zip(&simplex.nodes).zip(&simplex.gradients);
        corners()
            .enumerate()
            .for_each(|(a, ((&i, &node), gradient))| {
                mass[i] += simplex.volume / N as f64;
                corners()
                    .skip(a + 1)
                    .for_each(|((&j, &other), other_gradient)| {
                        let weight = (gradient * other_gradient).value() * simplex.volume;
                        add(&mut stiffness, i, j, weight);
                        add(&mut stiffness, j, i, weight);
                        add(&mut stiffness, i, i, -weight);
                        add(&mut stiffness, j, j, -weight);
                        length += (&coordinates[node] - &coordinates[other]).norm();
                    })
            })
    });
    let count = simplices.len() * N * (N - 1) / 2;
    let step = length / count as f64;
    let time = (step * step).value();
    let mut heat: Entries = stiffness
        .iter()
        .map(|(&key, &value)| (key, time * value))
        .collect();
    (0..n).for_each(|i| add(&mut heat, i, i, mass[i]));
    let solver = SparseSolver::from_pattern(n, heat.keys().copied().collect(), true);
    let mut delta = Vector::zero(n);
    delta[source] = 1.0;
    let u = solve(&solver, |i, j| heat[&(i, j)], &delta)?;
    let mut divergence = Vector::zero(n);
    simplices.iter().for_each(|simplex| {
        let ids = simplex.nodes.map(local);
        let gradient: ShapeGradient<D> = simplex
            .gradients
            .iter()
            .zip(ids)
            .map(|(shape_gradient, i)| shape_gradient * u[i])
            .sum();
        if gradient.norm().value() > 0.0 {
            let direction = gradient.normalized();
            simplex
                .gradients
                .iter()
                .zip(ids)
                .for_each(|(shape_gradient, i)| {
                    divergence[i] -= simplex.volume * (shape_gradient * &direction).value()
                })
        }
    });
    divergence[source] = 0.0;
    let mut distances = solve(
        &solver,
        |i, j| {
            if i == source || j == source {
                f64::from(i == j)
            } else {
                stiffness[&(i, j)]
            }
        },
        &divergence,
    )?;
    distances[source] = 0.0;
    let minimum = distances.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(nodes
        .into_iter()
        .zip(distances.iter().map(|&d| Quantity::new(d - minimum)))
        .collect())
}

/// As [`Mesh::geodesic_distances_over`], from simplices already built for every element.
pub(crate) fn geodesic_distances_among<const D: usize, const N: usize>(
    coordinates: &Coordinates<D>,
    source: usize,
    simplices: &[Simplex<D, N>],
    elements: &[usize],
) -> Result<Vec<(usize, Quantity<Length>)>, &'static str> {
    let among = elements
        .iter()
        .map(|&element| simplices[element].clone())
        .collect::<Vec<_>>();
    heat(coordinates, source, &among)
}

impl<const D: usize> Mesh<D> {
    /// Approximate geodesic distances from a source node to every node,
    /// through a mesh of triangles or tetrahedra, by the heat method.[^1]
    ///
    /// [^1]: K. Crane, C. Weischedel, and M. Wardetzky, [ACM Trans. Graph. **32**, 152 (2013)](https://doi.org/10.1145/2516971.2516977).
    pub fn geodesic_distances(&self, source: usize) -> Result<Vec<Quantity<Length>>, &'static str> {
        let elements: Vec<usize> = (0..self.number_of_elements()).collect();
        let mut distances = vec![Quantity::new(f64::INFINITY); self.number_of_nodes()];
        self.geodesic_distances_over(source, &elements)?
            .into_iter()
            .for_each(|(node, distance)| distances[node] = distance);
        Ok(distances)
    }
    /// As [`Mesh::geodesic_distances`], but through only a subset of elements,
    /// returning the distance to each of their nodes in ascending node order.
    pub(crate) fn geodesic_distances_over(
        &self,
        source: usize,
        elements: &[usize],
    ) -> Result<Vec<(usize, Quantity<Length>)>, &'static str> {
        if let Some(triangles) = self.simplices_over::<3>(elements) {
            heat(self.coordinates(), source, &triangles)
        } else if let Some(tetrahedra) = self.simplices_over::<4>(elements) {
            heat(self.coordinates(), source, &tetrahedra)
        } else {
            Err(NOT_SIMPLICIAL)
        }
    }
}
