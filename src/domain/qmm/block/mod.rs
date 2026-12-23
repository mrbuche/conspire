pub mod mass;
#[cfg(test)]
mod test;
mod time_scale;

use crate::{
    domain::{
        nodal,
        nodal::block::solid::density::TakeDensity,
        qmm::{Discretization, InnerProducts},
    },
    units::Volume,
};

/// The nodal block over the quadrature points of a discretization.
pub type Block<C, R = ()> = nodal::block::Block<C, Masses<R>>;

/// What the masses of a block come from.
#[derive(Clone, Debug)]
pub struct Masses<R> {
    /// The integrals of the products of the approximation functions.
    inner_products: InnerProducts<Volume>,
    density: R,
}

impl<R, S> TakeDensity<S> for Masses<R> {
    type Output = Masses<S>;
    fn take_density(self, density: S) -> Masses<S> {
        Masses {
            inner_products: self.inner_products,
            density,
        }
    }
}

impl<C> From<(C, Discretization)> for Block<C> {
    fn from((constitutive_model, discretization): (C, Discretization)) -> Self {
        let (points, inner_products) = discretization.into_parts();
        Self::new(
            constitutive_model,
            points,
            Masses {
                inner_products,
                density: (),
            },
        )
    }
}
