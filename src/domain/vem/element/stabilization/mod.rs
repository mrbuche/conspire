use crate::{
    math::{
        Current, Quantity, QuantityVector, Reference, Scalar, Square, Tensor, TensorArray,
        TensorRank1, TensorRank1Vec, TensorRank2,
    },
    mechanics::{
        Dampings, FirstPiolaKirchhoffRateTangentStiffness, FirstPiolaKirchhoffTangentStiffness,
        Forces, Stiffnesses,
    },
    units::{Energy, ForcePerLength, ForcePerVelocity, Length, Power, ReciprocalLength, UnitMul},
    vem::element::{Element, ElementNodalCoordinates, ElementNodalVelocities},
};
use core::{iter::Sum, ops::Mul};

/// The stabilization of an element by the offsets of its nodes from their projection.
///
/// The offset of a node from the linear function that the projected deformation
/// gradient and the vertex average define is $`d_a = x_a - \bar{x} - \bar{F}(X_a - \bar{X})`$.
/// Since $`\bar{F}`$ is linear in the nodal coordinates, so is $`d = Mx`$, where $`M`$
/// depends only on the reference geometry. The stabilization energy
/// $`\tfrac{1}{2}\,s\,\alpha\,h\sum_a |d_a|^2`$ is then quadratic in $`x`$, with the constant
/// stiffness $`s\,\alpha\,h\,M^\mathsf{T}M`$, where $`\alpha`$ is the largest entry of the material
/// tangent stiffness at the identity, and $`h`$ is the diameter of the element.
///
/// This holds what depends only on the reference geometry, and applies $`M`$ and
/// $`M^\mathsf{T}`$ to the nodal values of any field that can be scaled and added, so that the
/// fields of vectors and of scalars share it.
pub struct NodalStabilization {
    length: Quantity<Length>,
    multiplier: Scalar,
    num_nodes: usize,
    projection: QuantityVector,
    projection_gram: QuantityVector,
}

impl NodalStabilization {
    /// Constructs the stabilization from the reference geometry of an element.
    pub(super) fn new(
        multiplier: Scalar,
        nodal_coordinates: &TensorRank1Vec<3, Reference, Length>,
        element_center: &TensorRank1<3, Reference, Length>,
        gradient_vectors: &TensorRank1Vec<3, Reference, ReciprocalLength>,
    ) -> Self {
        let num_nodes = nodal_coordinates.len();
        let length = nodal_coordinates
            .iter()
            .flat_map(|a| nodal_coordinates.iter().map(move |b| (a - b).norm()))
            .fold(Quantity::default(), Quantity::max);
        let inverse_num_nodes = 1.0 / num_nodes as Scalar;
        let projection = nodal_coordinates
            .iter()
            .enumerate()
            .flat_map(|(a, coordinate)| {
                let offset = coordinate - element_center;
                gradient_vectors
                    .iter()
                    .enumerate()
                    .map(|(b, gradient_vector)| {
                        Quantity::new((if a == b { 1.0 } else { 0.0 }) - inverse_num_nodes)
                            - gradient_vector * &offset
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<QuantityVector>();
        let projection_gram = (0..num_nodes)
            .flat_map(|b| {
                let projection = &projection;
                (0..num_nodes).map(move |c| {
                    (0..num_nodes)
                        .map(|a| projection[a * num_nodes + b] * projection[a * num_nodes + c])
                        .sum()
                })
            })
            .collect();
        Self {
            length,
            multiplier,
            num_nodes,
            projection,
            projection_gram,
        }
    }
    /// The factor that the stabilization is multiplied by.
    pub(super) fn multiplier(&self) -> Scalar {
        self.multiplier
    }
    /// The factor $`s\,\alpha\,h`$ that the stabilization is scaled by, with $`\alpha`$ the
    /// largest entry of the tangent of an undeformed, unyielded state: the tangent stiffness for
    /// the stabilization of the coordinates, or the rate tangent stiffness for that of the
    /// velocities.
    pub(super) fn scale<U>(
        &self,
        tangent_norm: Quantity<U>,
    ) -> Quantity<<Length as UnitMul<U>>::Output>
    where
        Length: UnitMul<U>,
    {
        self.multiplier * self.length * tangent_norm
    }
    /// The factor $`s\,\alpha\,h`$ for a field of scalars, with $`\alpha`$ the largest entry of
    /// the tangent of the flux at no gradient.
    pub(super) fn scalar_scale<U>(
        &self,
        tangent: Quantity<U>,
    ) -> Quantity<<U as UnitMul<Length>>::Output>
    where
        U: UnitMul<Length>,
    {
        tangent * self.length * self.multiplier
    }
    /// The offsets $`d = Mv`$ of the nodal values from their projection.
    pub(super) fn offsets<'a, T>(&self, values: impl IntoIterator<Item = &'a T>) -> Vec<T>
    where
        T: 'a + Sum,
        &'a T: Mul<Quantity, Output = T>,
    {
        let values = values.into_iter().collect::<Vec<_>>();
        (0..self.num_nodes)
            .map(|a| {
                values
                    .iter()
                    .zip(self.projection.iter().skip(a * self.num_nodes))
                    .map(|(&value, &entry)| value * entry)
                    .sum()
            })
            .collect()
    }
    /// The values $`M^\mathsf{T}d`$ that the offsets $`d`$ contribute to the nodes.
    pub(super) fn adjoint<T>(&self, offsets: &[T]) -> Vec<T>
    where
        T: Sum,
        for<'b> &'b T: Mul<Quantity, Output = T>,
    {
        (0..self.num_nodes)
            .map(|b| {
                offsets
                    .iter()
                    .enumerate()
                    .map(|(a, offset)| offset * self.projection[a * self.num_nodes + b])
                    .sum()
            })
            .collect()
    }
    /// The entry $`(M^\mathsf{T}M)_{bc}`$.
    pub(super) fn gram(&self, node_b: usize, node_c: usize) -> Quantity {
        self.projection_gram[node_b * self.num_nodes + node_c]
    }
    /// The quadratic form $`\tfrac{1}{2}\,k\sum_a |d_a|^2`$ of the offsets of the nodal values
    /// $`v`$ from their projection, with the factor $`k`$: the energy of the stabilization of
    /// the coordinates, or the dissipation of that of the velocities.
    pub(super) fn quadratic<'a, T, S, E>(
        &self,
        scale: Quantity<S>,
        values: impl IntoIterator<Item = &'a T>,
    ) -> E
    where
        T: 'a + Tensor + Sum,
        &'a T: Mul<Quantity, Output = T>,
        T::Unit: UnitMul<T::Unit>,
        Quantity<Square<T::Unit>>: Sum,
        Quantity<S>: Mul<Quantity<Square<T::Unit>>, Output = E>,
        E: Mul<Scalar, Output = E>,
    {
        let squares = self
            .offsets(values)
            .into_iter()
            .map(|offset| offset.norm_squared())
            .sum::<Quantity<Square<T::Unit>>>();
        let integral: E = scale * squares;
        integral * 0.5
    }
    /// The values $`k\,M^\mathsf{T}Mv`$ that the quadratic form contributes to the nodes, which
    /// are its derivative: the forces of the stabilization of the coordinates, or the viscous
    /// forces of that of the velocities.
    pub(super) fn force<'a, T, S, F>(
        &self,
        scale: Quantity<S>,
        values: impl IntoIterator<Item = &'a T>,
    ) -> Vec<F>
    where
        T: 'a + Sum + Mul<Quantity<S>, Output = F>,
        for<'b> &'b T: Mul<Quantity, Output = T>,
        Quantity<S>: Copy,
    {
        self.adjoint(&self.offsets(values))
            .into_iter()
            .map(|force| force * scale)
            .collect()
    }
    /// The entry $`k\,(M^\mathsf{T}M)_{bc}\,\mathbb{1}`$ of the derivative of those forces: the
    /// stiffness of the stabilization of the coordinates, or the damping of that of the
    /// velocities.
    pub(super) fn matrix<S, M>(&self, scale: Quantity<S>, node_b: usize, node_c: usize) -> M
    where
        TensorRank2<3, Current, Current>: Mul<Quantity<S>, Output = M>,
    {
        let unscaled = <TensorRank2<3, Current, Current> as Mul<Quantity>>::mul(
            TensorRank2::identity(),
            self.gram(node_b, node_c),
        );
        unscaled * scale
    }
}

impl Element {
    pub(super) fn stabilization_scale(
        &self,
        tangent: FirstPiolaKirchhoffTangentStiffness,
    ) -> Quantity<ForcePerLength> {
        self.stabilization.scale(tangent.norm_inf())
    }
    pub(super) fn stabilization_energy(
        &self,
        scale: Quantity<ForcePerLength>,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Quantity<Energy> {
        self.stabilization.quadratic(scale, nodal_coordinates)
    }
    pub(super) fn stabilization_forces(
        &self,
        scale: Quantity<ForcePerLength>,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Forces {
        self.stabilization
            .force(scale, nodal_coordinates)
            .into_iter()
            .collect()
    }
    pub(super) fn stabilization_stiffnesses(&self, scale: Quantity<ForcePerLength>) -> Stiffnesses {
        (0..self.stabilization.num_nodes)
            .map(|b| {
                (0..self.stabilization.num_nodes)
                    .map(|c| self.stabilization.matrix(scale, b, c))
                    .collect()
            })
            .collect()
    }
    /// The factor of the stabilization of the velocities, from the rate tangent stiffness of an
    /// undeformed, unyielded state.
    pub(super) fn stabilization_damping_scale(
        &self,
        rate_tangent: FirstPiolaKirchhoffRateTangentStiffness,
    ) -> Quantity<ForcePerVelocity> {
        self.stabilization.scale(rate_tangent.norm_inf())
    }
    /// The viscous dissipation of the stabilization, which is zero for affine velocities.
    pub(super) fn stabilization_dissipation(
        &self,
        scale: Quantity<ForcePerVelocity>,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Quantity<Power> {
        self.stabilization.quadratic(scale, nodal_velocities)
    }
    /// The viscous forces of the stabilization, which are the derivative of its dissipation.
    pub(super) fn stabilization_viscous_forces(
        &self,
        scale: Quantity<ForcePerVelocity>,
        nodal_velocities: &ElementNodalVelocities,
    ) -> Forces {
        self.stabilization
            .force(scale, nodal_velocities)
            .into_iter()
            .collect()
    }
    /// The dampings of the stabilization, which are the derivative of its viscous forces.
    pub(super) fn stabilization_dampings(&self, scale: Quantity<ForcePerVelocity>) -> Dampings {
        (0..self.stabilization.num_nodes)
            .map(|b| {
                (0..self.stabilization.num_nodes)
                    .map(|c| self.stabilization.matrix(scale, b, c))
                    .collect()
            })
            .collect()
    }
}
