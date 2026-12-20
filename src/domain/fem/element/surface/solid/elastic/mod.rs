use crate::{
    constitutive::solid::elastic::Elastic,
    domain::item::solid::elastic::ElasticItem,
    fem::element::{
        ElementNodalCoordinates, FiniteElementError,
        solid::{
            ElementNodalForcesSolid, ElementNodalStiffnessesSolid, SolidFiniteElement,
            elastic::{nodal_forces_contracted, nodal_stiffnesses_contracted},
        },
        surface::SurfaceElement,
    },
};

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<C> for SurfaceElement<G, N, O>
where
    C: Elastic,
    Self: SolidFiniteElement<G, 2, N, N>,
{
    type Forces = ElementNodalForcesSolid<N>;
    type Stiffnesses = ElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<ElementNodalForcesSolid<N>, FiniteElementError> {
        nodal_forces_contracted(self, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &ElementNodalCoordinates<N>,
    ) -> Result<ElementNodalStiffnessesSolid<N>, FiniteElementError> {
        nodal_stiffnesses_contracted(self, constitutive_model, nodal_coordinates)
    }
}
