use crate::domain::item::solid::viscoelastic::{
    ViscoelasticItem, nodal_dampings_contracted, nodal_forces_contracted,
    nodal_stiffnesses_contracted,
};

use crate::{
    constitutive::solid::viscoelastic::Viscoelastic,
    fem::element::{
        Element, ElementNodalCoordinates, ElementNodalVelocities, FiniteElementError,
        solid::{
            ElementNodalDampingsSolid, ElementNodalForcesSolid, ElementNodalStiffnessesSolid,
            SolidFiniteElement,
        },
    },
};

pub trait ViscoelasticFiniteElement<
    C,
    const G: usize,
    const M: usize,
    const N: usize,
    const P: usize,
> where
    C: Viscoelastic,
    Self: SolidFiniteElement<G, M, N, P>
        + ViscoelasticItem<
            C,
            Forces = ElementNodalForcesSolid<N>,
            Stiffnesses = ElementNodalStiffnessesSolid<N>,
            Dampings = ElementNodalDampingsSolid<N>,
            Error = FiniteElementError,
        >,
{
}

impl<T, C, const G: usize, const M: usize, const N: usize, const P: usize>
    ViscoelasticFiniteElement<C, G, M, N, P> for T
where
    C: Viscoelastic,
    T: SolidFiniteElement<G, M, N, P>
        + ViscoelasticItem<
            C,
            Forces = ElementNodalForcesSolid<N>,
            Stiffnesses = ElementNodalStiffnessesSolid<N>,
            Dampings = ElementNodalDampingsSolid<N>,
            Error = FiniteElementError,
        >,
{
}

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<C> for Element<3, G, N, O>
where
    C: Viscoelastic,
    Self: SolidFiniteElement<G, 3, N, N>,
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
