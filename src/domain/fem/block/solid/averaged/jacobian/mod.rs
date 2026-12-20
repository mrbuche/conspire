use crate::fem::{
    block::Block,
    element::solid::averaged::jacobian::{AveragedJacobian, AveragedJacobianElement, Averaging},
};

impl<C, F, const G: usize, const M: usize, const N: usize, const P: usize, R, H> AveragedJacobian
    for Block<C, F, G, M, N, P, R, H>
{
    type Output<A> = Block<C, AveragedJacobianElement<F, A>, G, M, N, P, R, H>;
    fn with_averaged_jacobian<A>(self, averaging: A) -> Self::Output<A>
    where
        A: Averaging + Copy,
    {
        Block {
            constitutive_model: self.constitutive_model,
            connectivity: self.connectivity,
            elements: self
                .elements
                .into_iter()
                .map(|element| (element, averaging).into())
                .collect(),
            density: self.density,
            heat_capacity: self.heat_capacity,
        }
    }
}
