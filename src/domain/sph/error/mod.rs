//! The errors of setting up the particles.

use core::{
    error::Error,
    fmt::{self, Display, Formatter},
};

/// What kept the particles from being set up.
///
/// The error is plain data, with the index of the particle where there is one.
#[derive(Debug, PartialEq)]
pub enum ParticleError {
    /// There are not as many volumes as there are coordinates.
    Lengths {
        /// The number of coordinates.
        coordinates: usize,
        /// The number of volumes.
        volumes: usize,
    },
    /// The support radius is not a positive number.
    Radius,
    /// The thickness the regions of the particles are extruded by is not a positive number.
    Thickness,
    /// The content of the particle, its length, area, or volume, is not a positive number.
    Volume(usize),
    /// The particle has too few neighbors, or they lie in a plane or on a line, so the kernel
    /// sums around it cannot be corrected to reproduce a linear field.
    Singular(usize),
}

impl Display for ParticleError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lengths {
                coordinates,
                volumes,
            } => write!(
                f,
                "There are {coordinates} coordinates but {volumes} volumes."
            ),
            Self::Radius => write!(f, "The support radius is not a positive number."),
            Self::Thickness => write!(
                f,
                "The thickness the particles are extruded by is not a positive number."
            ),
            Self::Volume(particle) => {
                write!(
                    f,
                    "The volume of particle {particle} is not a positive number."
                )
            }
            Self::Singular(particle) => write!(
                f,
                "The neighbors of particle {particle} do not span space, so its kernel sums cannot be corrected."
            ),
        }
    }
}

impl Error for ParticleError {}
