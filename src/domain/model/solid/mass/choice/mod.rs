//! The choice of the masses of a model, lumped or consistent, that a load or a run asks for.

use super::{
    ConsistentMassElements, InertialMass, LumpedMassElements, NodalLumpedMasses, NodalMasses,
};
use crate::domain::Model;

use crate::domain::lumping::{Consistent, Lumped};

/// Which masses are used, taken from the blocks of the model.
///
/// The model makes the masses from the same densities that the estimate of the stability limit
/// uses, so the two cannot disagree, and none are passed in.
pub trait MassChoice<M, const D: usize> {
    /// The masses of the choice.
    type Mass: InertialMass<D>;
    /// The masses of the model.
    fn masses(self, model: &M) -> Self::Mass;
}

impl<B, const D: usize> MassChoice<Model<B, D>, D> for Lumped
where
    B: LumpedMassElements<D>,
{
    type Mass = NodalLumpedMasses;
    fn masses(self, model: &Model<B, D>) -> NodalLumpedMasses {
        model.nodal_lumped_masses()
    }
}

impl<B, const D: usize> MassChoice<Model<B, D>, D> for Consistent
where
    B: ConsistentMassElements,
{
    type Mass = NodalMasses;
    fn masses(self, model: &Model<B, D>) -> NodalMasses {
        model.nodal_masses()
    }
}
