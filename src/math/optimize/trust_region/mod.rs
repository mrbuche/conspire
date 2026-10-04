use super::super::{Norm, Scalar, Tensor, Vector};

/// How far a step is trusted to follow the model it was built from.
#[derive(Clone, Copy, Debug, Default)]
pub enum TrustRegion {
    /// The step is shortened to a radius that never adapts.
    Fixed { radius: Scalar, norm: Norm },
    /// The step is taken whole, however far the model carries it.
    #[default]
    None,
}

impl TrustRegion {
    /// Shortens the decrements together to the radius, each measured over its
    /// leading entries only, so that the direction survives.
    pub(crate) fn limit(&self, decrements: &mut [(&mut Vector, usize)]) {
        if let Self::Fixed { radius, norm } = *self {
            let size = norm.over(
                decrements
                    .iter()
                    .flat_map(|(decrement, variables)| decrement.iter().take(*variables).copied()),
            );
            if size > radius {
                decrements
                    .iter_mut()
                    .for_each(|(decrement, _)| **decrement *= radius / size)
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::{Norm, TrustRegion};
    use crate::math::Vector;

    const REGION: TrustRegion = TrustRegion::Fixed {
        radius: 1.0,
        norm: Norm::Chebyshev,
    };

    #[test]
    fn a_step_outside_the_radius_is_shortened_whole() {
        let mut a = Vector::from(vec![4.0, -2.0]);
        let mut b = Vector::from(vec![1.0, 0.5]);
        REGION.limit(&mut [(&mut a, 2), (&mut b, 2)]);
        assert_eq!(a[0], 1.0);
        assert_eq!(a[1], -0.5);
        assert_eq!(b[0], 0.25);
        assert_eq!(b[1], 0.125);
    }

    #[test]
    fn a_step_inside_the_radius_or_with_no_region_is_left_alone() {
        let mut a = Vector::from(vec![0.5, -0.25]);
        REGION.limit(&mut [(&mut a, 2)]);
        assert_eq!(a[0], 0.5);
        let mut b = Vector::from(vec![40.0, 1.0]);
        TrustRegion::None.limit(&mut [(&mut b, 2)]);
        assert_eq!(b[0], 40.0);
    }

    #[test]
    fn only_the_leading_entries_are_measured() {
        let mut a = Vector::from(vec![0.5, 100.0]);
        REGION.limit(&mut [(&mut a, 1)]);
        assert_eq!(a[1], 100.0);
    }
}
