use crate::{
    constitutive::thermal::conduction::ThermalConduction,
    domain::{
        ElementModelError, NodalReferenceCoordinates,
        block::lumped::LumpedItems,
        diffusion::DiffusionElements,
        nodal::{
            block::Block,
            node::{Node, diffusion::DiffusionNode},
        },
        thermal::{NodalTemperatures, time_scale::ThermalRateItems},
    },
    math::Quantity,
    units::{HeatCapacity, Rate, VolumetricHeatCapacity},
};

/// The rate of a block of nodes is bounded by the sums of the rows of its assembled conduction
/// stiffness.
///
/// By Gershgorin's theorem, the largest eigenvalue of $`\mathbf{C}^{-1}\mathbf{K}`$ for the
/// lumped heat capacities $`\mathbf{C}`$ is no larger than
///
/// ```math
/// \max_i\frac{1}{C_i}\sum_j|K_{ij}|,
/// ```
///
/// which is close to it, and does not grow with the number of neighbors of a node as the rate of
/// the patch of a node does, since that has to share the heat capacity of each neighbor among
/// the patches that it is in.
impl<C, R, const D: usize> ThermalRateItems<D> for Block<C, R, D>
where
    C: ThermalConduction<D>,
    Node<D>: DiffusionNode<C, D>,
    Self: LumpedItems<VolumetricHeatCapacity, D, Lump = Quantity<HeatCapacity>>,
{
    fn largest_diffusive_rate(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<Quantity<Rate>, ElementModelError> {
        let stiffnesses = DiffusionElements::nodal_stiffnesses(self, nodal_temperatures)?;
        Ok(stiffnesses
            .into_iter()
            .enumerate()
            .map(|(node, row)| {
                row.entries()
                    .map(|(_, entry)| entry.abs())
                    .sum::<Quantity<_>>()
                    / self.own_lump(node, reference_coordinates)
            })
            .fold(Quantity::default(), Quantity::max))
    }
}
