#[cfg(test)]
mod test;

use crate::fem::{
    Blocks, Model,
    element::solid::averaged::jacobian::{AveragedJacobian, Averaging},
};

impl<B1, B2> AveragedJacobian for Blocks<B1, B2>
where
    B1: AveragedJacobian,
    B2: AveragedJacobian,
{
    type Output<A> = Blocks<B1::Output<A>, B2::Output<A>>;
    fn with_averaged_jacobian<A>(self, averaging: A) -> Self::Output<A>
    where
        A: Averaging + Copy,
    {
        Blocks(
            self.0.with_averaged_jacobian(averaging),
            self.1.with_averaged_jacobian(averaging),
        )
    }
}

impl<B, const D: usize> AveragedJacobian for Model<B, D>
where
    B: AveragedJacobian,
{
    type Output<A> = Model<B::Output<A>, D>;
    fn with_averaged_jacobian<A>(self, averaging: A) -> Self::Output<A>
    where
        A: Averaging + Copy,
    {
        Model {
            blocks: self.blocks.with_averaged_jacobian(averaging),
            coordinates: self.coordinates,
            node_sets: self.node_sets,
            side_sets: self.side_sets,
        }
    }
}
