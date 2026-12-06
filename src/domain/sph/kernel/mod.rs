#[cfg(test)]
mod test;

use crate::math::Scalar;
use core::f64::consts::PI;

/// The function that weights the neighbors of a particle by their distance.
///
/// Every kernel has compact support: it vanishes from the support radius $`R`$ outward. The
/// kernel is given in terms of the distance in units of the support radius, $`q=r/R`$, so that
///
/// ```math
/// W(r)=\frac{1}{R^3}\,w(q),\qquad \nabla W(\boldsymbol{r})=\frac{1}{R^4}\,w'(q)\,\hat{\boldsymbol{r}},
/// ```
///
/// and $`w`$ is normalized so that $`W`$ integrates to one over space. The scaling by the support
/// radius is left to the caller, which knows the units.
///
/// The gradient of the kernel is what the gradient vectors of the particles are made from, as
/// described in the [module](crate::domain::sph) documentation.
#[derive(Clone, Copy, Debug, Default)]
pub enum Kernel {
    /// Wendland's $`C^2`$ kernel, $`w(q)=\frac{21}{2\pi}(1-q)^4(4q+1)`$, which is positive and has
    /// no inflection that makes particles clump.
    #[default]
    WendlandC2,
    /// The cubic spline, which is the classic kernel of smoothed particle hydrodynamics.
    CubicSpline,
}

impl Kernel {
    /// The shape $`w(q)`$ of the kernel at the distance $`q=r/R`$ in units of the support radius.
    pub fn shape(&self, q: Scalar) -> Scalar {
        if !(0.0..1.0).contains(&q) {
            return 0.0;
        }
        match self {
            Self::WendlandC2 => 21.0 / (2.0 * PI) * (1.0 - q).powi(4) * (4.0 * q + 1.0),
            Self::CubicSpline => {
                8.0 / PI
                    * if q < 0.5 {
                        1.0 - 6.0 * q * q + 6.0 * q * q * q
                    } else {
                        2.0 * (1.0 - q).powi(3)
                    }
            }
        }
    }
    /// The derivative $`w'(q)`$ of the shape, with respect to the distance in units of the
    /// support radius.
    pub fn derivative(&self, q: Scalar) -> Scalar {
        if !(0.0..1.0).contains(&q) {
            return 0.0;
        }
        match self {
            Self::WendlandC2 => -210.0 / PI * q * (1.0 - q).powi(3),
            Self::CubicSpline => {
                8.0 / PI
                    * if q < 0.5 {
                        -12.0 * q + 18.0 * q * q
                    } else {
                        -6.0 * (1.0 - q).powi(2)
                    }
            }
        }
    }
}
