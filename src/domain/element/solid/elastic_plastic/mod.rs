use crate::{
    constitutive::solid::elastic_plastic::{ElasticPlastic, StepError},
    domain::element::solid::{SolidElement, plastic::PlasticStateVariables},
    math::optimize::{Direct, NewtonRaphson, ResidualMerit},
    mechanics::Scalar,
};

/// The residuals and tangent blocks of one item of the monolithic system, in the item's own
/// numbering: `3 * N` nodal unknowns, then the local unknowns of each integration point in
/// turn. Matrices are row-major.
pub struct MonolithicElement {
    pub residual_global: Vec<Scalar>,
    pub residual_local: Vec<Scalar>,
    pub tangent_uu: Vec<Scalar>,
    pub tangent_uv: Vec<Scalar>,
    pub tangent_vu: Vec<Scalar>,
    pub tangent_vv: Vec<Scalar>,
}

pub trait ElasticPlasticElement<C, const G: usize>
where
    C: ElasticPlastic,
    Self: SolidElement,
{
    type Forces;
    type Stiffnesses;
    type Error;
    const MONOLITHIC: bool = false;
    /// The monolithic system of the item, evaluated with the local unknowns of every
    /// integration point given as trial values, `SIZE` consecutive entries per point, or
    /// `None` for an item that does not support the monolithic solve.
    fn monolithic(
        &self,
        _constitutive_model: &C,
        _nodal_coordinates: &Self::Coordinates,
        _state_variables: &PlasticStateVariables<G>,
        _local: &[Scalar],
    ) -> Option<Result<MonolithicElement, Self::Error>> {
        None
    }
    /// The nodal forces and the nodal stiffnesses, with the plastic step of every
    /// integration point solved once for both by the local solver.
    fn nodal_forces_and_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        state_variables: &PlasticStateVariables<G>,
        local_solver: &NewtonRaphson<Direct, impl ResidualMerit>,
    ) -> Result<(Self::Forces, Self::Stiffnesses), Self::Error>;
    /// The nodal stiffnesses of the elastic response with the plastic state held, with
    /// no plastic step taken: the instantaneous stiffness of small motions about it.
    fn nodal_elastic_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        state_variables: &PlasticStateVariables<G>,
    ) -> Result<Self::Stiffnesses, Self::Error>;
    fn updated_state(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &Self::Coordinates,
        state_variables: &PlasticStateVariables<G>,
        local_solver: &NewtonRaphson<Direct, impl ResidualMerit>,
    ) -> Result<PlasticStateVariables<G>, Self::Error>;
    /// The error indicators of a load step, from the coordinates and the plastic states at
    /// its two ends, the larger over the integration points.
    fn step_error(
        &self,
        constitutive_model: &C,
        nodal_coordinates_old: &Self::Coordinates,
        nodal_coordinates: &Self::Coordinates,
        state_variables: &PlasticStateVariables<G>,
        updated_state: &PlasticStateVariables<G>,
    ) -> Result<StepError, Self::Error>;
}
