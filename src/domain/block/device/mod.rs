#[cfg(test)]
mod test;

mod layout;

pub use layout::DeviceLayout;

const ROUNDING: f64 = 1e-9;

/// What kind of element a block has, which is which kernel makes the forces of its elements.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceKind {
    /// Elements that integrate at all of their points, with what the elements share.
    Full,
    /// Elements of one integration point, which have what they need stored for each of them.
    Stabilized,
}

/// A block of a model as the kernels take it: what kernel makes the forces of its elements, the
/// model parameters, what its elements share, what each has of its own, and the element layout.
pub struct DeviceBlock {
    /// What kind of element the block has.
    pub kind: DeviceKind,
    /// The name of its model in the names of the kernels.
    pub model: &'static str,
    /// The parameters of the model.
    pub parameters: Vec<f64>,
    /// The integration points of each element.
    pub points: usize,
    /// The derivatives of the shape functions at the integration points of the element.
    pub derivatives: Vec<f64>,
    /// The weights of the integration points of the parametric element.
    pub weights: Vec<f64>,
    /// The number of values that each element has of its own.
    pub values_per_item: usize,
    /// The values of the elements, with the element last as in the layout.
    pub values: Vec<f64>,
    /// The layout of the elements.
    pub layout: DeviceLayout,
    /// The lumped masses of the nodes of the elements, laid out as the connectivity is, which
    /// are none if the time step of the block cannot be checked.
    pub masses: Vec<f64>,
    /// What each element adds to the bound on its squared angular frequency beyond what its
    /// integration points give, which are none if the masses are none.
    pub added_squared_frequencies: Vec<f64>,
}

/// Something made of blocks that a device can run, in the order that the forces are added in.
pub trait DeviceBlocks {
    /// Adds the blocks that it is made of to `blocks`.
    fn device_blocks(&self, blocks: &mut Vec<DeviceBlock>);
}

/// The mass that each of the nodes has from the lumped masses of the elements of the blocks.
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn assembled_masses(blocks: &[DeviceBlock], nodes: usize) -> Vec<f64> {
    let mut masses = vec![0.0; nodes];
    for block in blocks {
        for (&node, mass) in block.layout.connectivity.iter().zip(&block.masses) {
            masses[node as usize] += mass;
        }
    }
    masses
}

/// The first node with mass less than the `assembled` one, beyond rounding, or is not a number.
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn lighter_node(
    masses: impl IntoIterator<Item = f64>,
    assembled: &[f64],
) -> Option<usize> {
    masses
        .into_iter()
        .zip(assembled)
        .position(|(mass, &assembled)| mass.is_nan() || mass < assembled * (1.0 - ROUNDING))
}
