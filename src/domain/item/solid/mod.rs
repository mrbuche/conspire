#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) mod contraction;
pub mod elastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub mod elastic_hyperviscous;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod elastic_plastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod elastic_viscoplastic;
#[cfg_attr(
    not(any(feature = "cbm", feature = "fem", feature = "sph")),
    allow(dead_code)
)]
pub(crate) mod embed;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod hyperelastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod hyperelastic_plastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod hyperelastic_viscoplastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub mod hyperviscoelastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod integration;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub mod plastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod projection;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub mod viscoelastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub mod viscoplastic;

pub trait SolidItem {
    type Coordinates;
    type Velocities;
    type DeformationGradients;
    type DeformationGradientRates;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &Self::Coordinates,
    ) -> Self::DeformationGradients;
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &Self::Coordinates,
        nodal_velocities: &Self::Velocities,
    ) -> Self::DeformationGradientRates;
}
