use crate::{
    domain::sph::ParticleError,
    math::{Quantity, TensorArray},
    units::{Area, Length, Volume},
};

/// The regions the particles stand for, in `D` dimensions of space.
pub trait Particles<const D: usize> {
    /// The content of each region, with the thickness applied, for the support radius.
    fn extrude(&self, radius: Quantity<Length>) -> Result<Extruded, ParticleError>;
}

/// The regions of the particles: the content of each in units of the support radius to the power
/// of the dimension of space, and the volume it is extruded to.
pub struct Extruded {
    pub(crate) contents: Vec<Quantity>,
    pub(crate) volumes: Vec<Quantity<Volume>>,
}

impl Particles<3> for [Quantity<Volume>] {
    fn extrude(&self, radius: Quantity<Length>) -> Result<Extruded, ParticleError> {
        Ok(Extruded {
            contents: self
                .iter()
                .map(|volume| volume / (radius * radius * radius))
                .collect(),
            volumes: self.to_vec(),
        })
    }
}

impl Particles<3> for Vec<Quantity<Volume>> {
    fn extrude(&self, radius: Quantity<Length>) -> Result<Extruded, ParticleError> {
        self.as_slice().extrude(radius)
    }
}

impl Particles<2> for (Vec<Quantity<Area>>, Quantity<Length>) {
    fn extrude(&self, radius: Quantity<Length>) -> Result<Extruded, ParticleError> {
        let (areas, thickness) = self;
        if thickness.is_nan() || *thickness <= Quantity::zero() {
            return Err(ParticleError::Thickness);
        }
        Ok(Extruded {
            contents: areas.iter().map(|area| area / (radius * radius)).collect(),
            volumes: areas.iter().map(|area| area * thickness).collect(),
        })
    }
}

impl Particles<1> for (Vec<Quantity<Length>>, Quantity<Area>) {
    fn extrude(&self, radius: Quantity<Length>) -> Result<Extruded, ParticleError> {
        let (lengths, cross_section) = self;
        if cross_section.is_nan() || *cross_section <= Quantity::zero() {
            return Err(ParticleError::Thickness);
        }
        Ok(Extruded {
            contents: lengths.iter().map(|length| length / radius).collect(),
            volumes: lengths
                .iter()
                .map(|length| length * cross_section)
                .collect(),
        })
    }
}
