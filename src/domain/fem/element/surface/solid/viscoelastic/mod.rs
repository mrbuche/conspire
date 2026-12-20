use crate::{
    constitutive::{ConstitutiveError, Unavailable, solid::viscoelastic::Viscoelastic},
    domain::item::solid::viscoelastic::ViscoelasticItem,
    fem::element::{
        ElementNodalCoordinates, ElementNodalVelocities, FiniteElementError,
        solid::{
            ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid,
            SolidFiniteElement,
            viscoelastic::{
                nodal_dampings_contracted, nodal_forces_contracted, nodal_stiffnesses_contracted,
            },
        },
        surface::SurfaceElement,
    },
    math::Tensor,
};

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<C>
    for SurfaceElement<G, N, O>
where
    C: Viscoelastic,
    Self: SolidFiniteElement<G, 2, N, N>,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Dampings = ElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<ElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<ElementNodalStiffnessesSolid<N>, FiniteElementError> {
        if !nodal_velocities.is_zero() {
            return Err(
                ConstitutiveError::Unavailable(Unavailable::StiffnessesAtNonzeroVelocity).into(),
            );
        }
        nodal_stiffnesses_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
        nodal_velocities: &ElementNodalVelocities<N>,
    ) -> Result<ElementNodalDampingsSolid<N>, FiniteElementError> {
        nodal_dampings_contracted(
            self,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}
