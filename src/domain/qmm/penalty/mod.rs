#[cfg(test)]
mod test;

use crate::{
    domain::{
        NodalCoordinates,
        boundary::{Conservative, ConservativeAt, Load, LoadAt, LoadStiffness, LoadStiffnessAt},
        qmm::{
            Discretization, InnerProducts,
            integration::{Faces, edge_faces, triangle_faces},
        },
        solid::{NodalForcesSolid, NodalStiffnessesSolid, NodalStiffnessesSolidSymmetric},
    },
    geometry::mesh::Mesh,
    math::{HessianAccumulate, Quantity, Scalar, Tensor, TensorArray, TensorRank2},
    mechanics::ReferenceCoordinate,
    units::{Area, Energy, Length, Mass, RateSquared, StressPerLength, Time, Volume},
};

/// A displacement component held near given values on faces, by a spring of a stiffness per
/// area that pulls on it.
///
/// The energy is that of the difference of the displacement from the values over the faces,
///
/// ```math
/// \Pi = \frac{\beta}{2}\int_\Gamma\left(u_h - \bar u\right)^2\,dA,
/// ```
///
/// so the values are only met in the limit of a large stiffness. It does not interpolate, so it
/// acts on every function that is nonzero on the faces.
///
/// A stiffness far above that of the body leaves a round-off in the forces that a tight residual
/// tolerance of a solver is below, and shortens the stable time step of explicit dynamics, which
/// a checked run allows for.
#[derive(Clone, Debug)]
pub struct Penalty<const D: usize> {
    /// The displacement component that is held.
    axis: usize,
    /// The force per area of the faces for a unit of difference.
    stiffness: Quantity<StressPerLength>,
    /// The integrals over the faces of the products of the functions.
    products: InnerProducts<Area>,
    /// The integral over the faces of each function times the values.
    targets: Vec<Quantity<Volume>>,
    /// The component of the reference coordinates of each seed.
    reference: Vec<Quantity<Length>>,
    /// The energy at no displacement.
    offset: Quantity<Energy>,
}

impl<const D: usize> Penalty<D> {
    fn check(&self, nodes: usize) -> Result<(), String> {
        if nodes == self.reference.len() {
            Ok(())
        } else {
            Err(format!(
                "a penalty is for {} nodes, and the model has {nodes}",
                self.reference.len()
            ))
        }
    }
    /// The displacement component of each seed.
    fn displacements(&self, nodal_coordinates: &NodalCoordinates<D>) -> Vec<Quantity<Length>> {
        nodal_coordinates
            .iter()
            .zip(&self.reference)
            .map(|(coordinate, reference)| coordinate[self.axis] - reference)
            .collect()
    }
    /// The integral over the faces of each function times the displacement.
    fn integrals(&self, displacements: &[Quantity<Length>]) -> Vec<Quantity<Volume>> {
        self.products
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&(node, product)| product * displacements[node])
                    .sum()
            })
            .collect()
    }
}

impl<const D: usize> Load<NodalCoordinates<D>, NodalForcesSolid<D>> for Penalty<D> {
    fn subtract_from(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.check(nodal_coordinates.len())?;
        self.integrals(&self.displacements(nodal_coordinates))
            .into_iter()
            .zip(&self.targets)
            .zip(residual.iter_mut())
            .for_each(|((integral, target), residual)| {
                residual[self.axis] += self.stiffness * (integral - target)
            });
        Ok(())
    }
}

impl<const D: usize> LoadAt<NodalCoordinates<D>, NodalForcesSolid<D>> for Penalty<D> {
    fn subtract_at(
        &self,
        _: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        residual: &mut NodalForcesSolid<D>,
    ) -> Result<(), String> {
        self.subtract_from(nodal_coordinates, residual)
    }
    /// The largest sum of a row of the stiffness over the mass of its node, which bounds the
    /// largest eigenvalue of the masses inverted against it.
    fn largest_squared_rate(&self, lumped_masses: &[Quantity<Mass>]) -> Quantity<RateSquared> {
        self.products
            .iter()
            .zip(lumped_masses)
            .map(|(row, &mass)| {
                let sum = row
                    .iter()
                    .map(|&(_, product)| product.abs())
                    .sum::<Quantity<_>>();
                self.stiffness * sum / mass
            })
            .fold(Quantity::default(), Quantity::max)
    }
}

impl<const D: usize> LoadStiffness<NodalCoordinates<D>, NodalStiffnessesSolid<D>> for Penalty<D> {
    fn add_stiffness_to(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), String> {
        self.check(nodal_coordinates.len())?;
        self.products.iter().enumerate().for_each(|(node_a, row)| {
            row.iter().for_each(|&(node_b, product)| {
                tangent[node_a][node_b][self.axis][self.axis] += self.stiffness * product
            })
        });
        Ok(())
    }
}

impl<const D: usize> LoadStiffnessAt<NodalCoordinates<D>, NodalStiffnessesSolid<D>> for Penalty<D> {
    fn add_stiffness_at(
        &self,
        _: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolid<D>,
    ) -> Result<(), String> {
        self.add_stiffness_to(nodal_coordinates, tangent)
    }
}

impl<const D: usize> LoadStiffness<NodalCoordinates<D>, NodalStiffnessesSolidSymmetric<D>>
    for Penalty<D>
{
    fn add_stiffness_to(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        tangent: &mut NodalStiffnessesSolidSymmetric<D>,
    ) -> Result<(), String> {
        self.check(nodal_coordinates.len())?;
        self.products.iter().enumerate().for_each(|(node_a, row)| {
            row.iter()
                .filter(|&&(node_b, _)| node_a <= node_b)
                .for_each(|&(node_b, product)| {
                    let mut block = TensorRank2::zero();
                    block[self.axis][self.axis] = self.stiffness * product;
                    tangent.accumulate(node_a, node_b, &block)
                })
        });
        Ok(())
    }
}

impl<const D: usize> Conservative<NodalCoordinates<D>, Quantity<Energy>> for Penalty<D> {
    fn potential_energy(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, String> {
        self.check(nodal_coordinates.len())?;
        let displacements = self.displacements(nodal_coordinates);
        let work = self
            .integrals(&displacements)
            .into_iter()
            .zip(&self.targets)
            .zip(&displacements)
            .map(|((integral, target), displacement)| {
                self.stiffness * (integral - target - target) * displacement
            })
            .sum::<Quantity<_>>();
        Ok(work * 0.5 + self.offset)
    }
}

impl<const D: usize> ConservativeAt<NodalCoordinates<D>, Quantity<Energy>> for Penalty<D> {
    fn potential_energy_at(
        &self,
        _: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<Energy>, String> {
        self.potential_energy(nodal_coordinates)
    }
}

impl<const D: usize> Discretization<D> {
    /// The penalty of a component on measured faces, where the value of each node of the faces
    /// is taken as linear over each face.
    fn measured_penalty<const N: usize>(
        &self,
        faces: Faces<N, Area>,
        products: InnerProducts<Area>,
        number_of_nodes: usize,
        axis: usize,
        value: impl Fn(usize) -> Quantity<Length>,
        stiffness: Quantity<StressPerLength>,
    ) -> Result<Penalty<D>, &'static str> {
        if axis >= D {
            return Err("the component of a penalty must be of one of the dimensions");
        }
        if stiffness.is_nan() || stiffness <= Quantity::default() {
            return Err("the stiffness of a penalty must be positive");
        }
        let mut loads = vec![Quantity::default(); number_of_nodes];
        let mut square = Quantity::default();
        faces.iter().for_each(|&(nodes, area)| {
            let values = nodes.map(&value);
            let sum = values.iter().copied().sum::<Quantity<_>>();
            let share = area / (N * (N + 1)) as Scalar;
            nodes.iter().zip(&values).for_each(|(&node, own)| {
                loads[node] += share * (sum + own);
                square += share * (sum + own) * own;
            })
        });
        let targets = self
            .basis
            .values
            .iter()
            .map(|values| {
                values
                    .iter()
                    .map(|&(node, value)| loads[node] * value)
                    .sum()
            })
            .collect();
        Ok(Penalty {
            axis,
            stiffness,
            products,
            targets,
            reference: self.coordinates.iter().map(|seed| seed[axis]).collect(),
            offset: 0.5 * stiffness * square,
        })
    }
}

impl Discretization {
    /// A penalty that holds a displacement component on triangular faces of the mesh near the
    /// values of a function of the position.
    pub fn penalty(
        &self,
        mesh: &Mesh<3>,
        faces: &[Vec<usize>],
        axis: usize,
        value: impl Fn(&ReferenceCoordinate<3>) -> Quantity<Length>,
        stiffness: Quantity<StressPerLength>,
    ) -> Result<Penalty<3>, &'static str> {
        self.measured_penalty(
            triangle_faces(mesh, faces)?,
            mesh.face_inner_products(&self.basis, faces)?,
            mesh.number_of_nodes(),
            axis,
            |node| value(&mesh.coordinates()[node]),
            stiffness,
        )
    }
}

impl Discretization<2> {
    /// A penalty that holds a displacement component on edges of the mesh near the values of a
    /// function of the position, through the thickness.
    pub fn penalty(
        &self,
        mesh: &Mesh<2>,
        faces: &[Vec<usize>],
        axis: usize,
        value: impl Fn(&ReferenceCoordinate<2>) -> Quantity<Length>,
        stiffness: Quantity<StressPerLength>,
    ) -> Result<Penalty<2>, &'static str> {
        let thickness = self
            .thickness
            .expect("an extruded discretization has a thickness");
        let areas = edge_faces(mesh, faces)?
            .into_iter()
            .map(|(nodes, length)| (nodes, length * thickness))
            .collect();
        let products = mesh
            .face_inner_products(&self.basis, faces)?
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(function, length)| (function, length * thickness))
                    .collect()
            })
            .collect();
        self.measured_penalty(
            areas,
            products,
            mesh.number_of_nodes(),
            axis,
            |node| value(&mesh.coordinates()[node]),
            stiffness,
        )
    }
}
