pub mod mass;
#[cfg(test)]
mod test;
mod time_scale;

use crate::{
    domain::{
        nodal,
        nodal::block::solid::density::TakeDensity,
        qmm::{Discretization, InnerProducts, Planar},
    },
    units::Volume,
};

/// The nodal block over the quadrature points of a discretization.
pub type Block<C, R = (), const D: usize = 3> = nodal::block::Block<C, Masses<R>, D>;

/// What the masses of a block come from.
#[derive(Clone, Debug)]
pub struct Masses<R> {
    /// The integrals of the products of the approximation functions.
    inner_products: InnerProducts<Volume>,
    /// The mass density, which is `()` until the block is given one.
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

impl<C, const D: usize> From<(C, Discretization<D>)> for Block<C, (), D> {
    fn from((constitutive_model, discretization): (C, Discretization<D>)) -> Self {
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

impl<C> From<(C, Planar)> for Block<C, (), 2> {
    fn from((constitutive_model, planar): (C, Planar)) -> Self {
        (constitutive_model, planar.discretization).into()
    }
}
