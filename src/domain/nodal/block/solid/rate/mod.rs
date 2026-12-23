use crate::{
    domain::{
        ElementModelError, NodalCoordinates, NodalReferenceCoordinates,
        block::lumped::LumpedItems,
        nodal::block::Block,
        solid::{
            NodalStiffnessesSolid,
            elastic::{ElasticElements, ElasticItems},
            time_scale::ElasticRateItems,
        },
    },
    math::Quantity,
    units::{Density, Mass, RateSquared},
};

/// The largest sum of a row of a stiffness over the mass of the node of the row, which bounds the
/// largest eigenvalue of the masses inverted against the stiffness.
pub(crate) fn row_sum_bound<const D: usize>(
    stiffnesses: NodalStiffnessesSolid<D>,
    mass_of: impl Fn(usize) -> Quantity<Mass>,
) -> Quantity<RateSquared> {
    stiffnesses
        .into_iter()
        .enumerate()
        .map(|(node, row)| {
            let mass = mass_of(node);
            (0..D)
                .map(|component| {
                    row.entries()
                        .map(|(_, block)| {
                            (0..D)
                                .map(|other| block[component][other].abs())
                                .sum::<Quantity<_>>()
                        })
                        .sum::<Quantity<_>>()
                        / mass
                })
                .fold(Quantity::default(), Quantity::max)
        })
        .fold(Quantity::default(), Quantity::max)
}

/// The rate squared of a block of nodes is bounded by the sums of the rows of its assembled
/// stiffness.
///
/// By Gershgorin's theorem, the largest eigenvalue of $`\mathbf{M}^{-1}\mathbf{K}`$ for the
/// lumped masses $`\mathbf{M}`$ is no larger than
///
/// ```math
/// \max_{i,a}\frac{1}{M_i}\sum_{j,b}|K_{ia\,jb}|,
/// ```
///
/// where $`a`$ and $`b`$ are the components, which is close to it, and does not grow with the
/// number of neighbors of a node as the rate squared of the patch of a node does, since that has
/// to share the mass of each neighbor among the patches that it is in.
impl<C, R, const D: usize> ElasticRateItems<D> for Block<C, R, D>
where
    Self: ElasticItems<D> + LumpedItems<Density, D, Lump = Quantity<Mass>>,
{
    fn largest_squared_rate(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_coordinates: &NodalCoordinates<D>,
    ) -> Result<Quantity<RateSquared>, ElementModelError> {
        Ok(row_sum_bound(
            ElasticElements::nodal_stiffnesses(self, nodal_coordinates)?,
            |node| self.own_lump(node, reference_coordinates),
        ))
    }
}
