//! Quasi-meshfree methods.

pub mod block;
pub mod boundary {
    pub use crate::domain::boundary::{
        BoundaryConditions, Component, Condition, Conservative, ConservativeAt, Constrain,
        ConstrainAt, Direct, Displacement, Enforcement, Fixed, Layout, Left, Load, LoadAt,
        LoadStiffness, LoadStiffnessAt, Loads, NodalDof, NodalState, PowerAt, Prescribable,
        Prescribed, Right, Rows, Solid, SolidRate, Static, Timed, Velocity,
    };
}
mod discretization;
#[cfg(test)]
mod dynamics;
pub mod mass {
    pub use crate::domain::solid::mass::{
        ConsistentMassElements, InertialMass, InverseMass, LumpedMassElements, MassMatrix,
        NodalLumpedMasses, NodalMasses,
    };
}

pub use crate::domain::{
    ElementModelError, Minimize, Model, NodalCoordinates, NodalReferenceCoordinates,
    NodalVelocities, Root,
    block::Elements,
    lumping::{Consistent, Lumped},
    solid::{
        NodalForcesSolid, NodalStiffnessesSolid, SolidElements,
        dynamics::{ElasticExplicitDynamics, ElasticImplicitDynamics, Execution, Stability},
        elastic::ElasticElements,
        hyperelastic::HyperelasticElements,
        mass::MassChoice,
    },
    stability::{Checked, Unchecked},
};
pub use discretization::{Discretization, Support};
