//! The nodal stabilization of the virtual element.
//!
//! The offset of a node from the linear function that the projected deformation
//! gradient and the vertex average define is $`d_a = x_a - \bar{x} - \bar{F}(X_a - \bar{X})`$.
//! Since $`\bar{F}`$ is linear in the nodal coordinates, so is $`d = Mx`$, where $`M`$
//! depends only on the reference geometry. The stabilization energy
//! $`\tfrac{1}{2}\,s\,\alpha\,h\sum_a |d_a|^2`$ is then quadratic in $`x`$, with the constant
//! stiffness $`s\,\alpha\,h\,M^\mathsf{T}M`$, where $`\alpha`$ is the largest entry of the material
//! tangent stiffness at the identity, and $`h`$ is the diameter of the element.

use crate::{
    constitutive::solid::elastic::Elastic,
    math::{
        Current, Quantity, QuantityVector, Reference, Scalar, Tensor, TensorArray, TensorRank1,
        TensorRank1Vec, TensorRank2,
    },
    mechanics::{CurrentCoordinate, DeformationGradient, Forces, Stiffnesses},
    units::{Area, Energy, ForcePerLength, Length, ReciprocalLength},
    vem::element::{Element, ElementNodalCoordinates, VirtualElement, VirtualElementError},
};

/// Returns the diameter, the matrix $`M`$ and the matrix $`M^\mathsf{T}M`$, both row-major.
pub(super) fn reference_projection(
    nodal_coordinates: &TensorRank1Vec<3, Reference, Length>,
    element_center: &TensorRank1<3, Reference, Length>,
    gradient_vectors: &TensorRank1Vec<3, Reference, ReciprocalLength>,
) -> (Quantity<Length>, QuantityVector, QuantityVector) {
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
    let gram = (0..num_nodes)
        .flat_map(|b| {
            let projection = &projection;
            (0..num_nodes).map(move |c| {
                (0..num_nodes)
                    .map(|a| projection[a * num_nodes + b] * projection[a * num_nodes + c])
                    .sum()
            })
        })
        .collect();
    (length, projection, gram)
}

impl Element {
    /// The factor $`s\,\alpha\,h`$ that the stabilization is scaled by.
    pub(super) fn stabilization_scale<C>(
        &self,
        constitutive_model: &C,
    ) -> Result<Quantity<ForcePerLength>, VirtualElementError>
    where
        C: Elastic,
    {
        let tangent = constitutive_model
            .first_piola_kirchhoff_tangent_stiffness(&DeformationGradient::identity())?;
        Ok(self.stabilization() * self.length * tangent.norm_inf())
    }
    /// The offsets $`d = Mx`$ of the nodes from their projection.
    fn nodal_offsets(
        &self,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> ElementNodalCoordinates {
        let num_nodes = nodal_coordinates.len();
        (0..num_nodes)
            .map(|a| {
                nodal_coordinates
                    .iter()
                    .zip(self.projection.iter().skip(a * num_nodes).take(num_nodes))
                    .map(|(coordinate, &entry)| coordinate * entry)
                    .sum()
            })
            .collect()
    }
    pub(super) fn stabilization_energy(
        &self,
        scale: Quantity<ForcePerLength>,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Quantity<Energy> {
        scale
            * self
                .nodal_offsets(nodal_coordinates)
                .iter()
                .map(|offset| offset.norm_squared())
                .sum::<Quantity<Area>>()
            * 0.5
    }
    pub(super) fn stabilization_forces(
        &self,
        scale: Quantity<ForcePerLength>,
        nodal_coordinates: &ElementNodalCoordinates,
    ) -> Forces {
        let num_nodes = nodal_coordinates.len();
        let offsets = self.nodal_offsets(nodal_coordinates);
        (0..num_nodes)
            .map(|b| {
                offsets
                    .iter()
                    .enumerate()
                    .map(|(a, offset)| offset * self.projection[a * num_nodes + b])
                    .sum::<CurrentCoordinate>()
                    * scale
            })
            .collect()
    }
    pub(super) fn stabilization_stiffnesses(&self, scale: Quantity<ForcePerLength>) -> Stiffnesses {
        let num_nodes = self.projection_gram.len().isqrt();
        (0..num_nodes)
            .map(|b| {
                (0..num_nodes)
                    .map(|c| {
                        TensorRank2::<3, Current, Current>::identity()
                            * self.projection_gram[b * num_nodes + c]
                            * scale
                    })
                    .collect()
            })
            .collect()
    }
}
