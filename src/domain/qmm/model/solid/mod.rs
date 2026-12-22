#[cfg(test)]
mod dynamics;

pub mod modal;

pub mod mass {
    pub use crate::domain::solid::mass::{
        ConsistentMassElements, FixedLumpedMasses, InertialMass, InverseMass, LumpedMassElements,
        MassMatrix, NodalLumpedMasses, NodalMasses,
    };
}
