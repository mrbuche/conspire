use super::{Block, Densities, density::NoDensity};
use crate::{
    constitutive::{FromParameters, solid::Solid},
    domain::{
        block::device::{DeviceBlock, DeviceBlocks, DeviceLayout},
        parallel::{SETUP_CHUNK, collect_items, setup_workers},
    },
    fem::element::{DeviceElement, mass::IntegrationDensities},
    math::Tensor,
};

/// The densities of a block as a device takes them, if the block has any.
pub trait DeviceDensities<const G: usize> {
    /// The densities at the integration points of an element.
    fn device_densities(&self, element: usize) -> Option<IntegrationDensities<G>>;
}

impl<R, const G: usize> DeviceDensities<G> for R
where
    R: Densities<G>,
{
    fn device_densities(&self, element: usize) -> Option<IntegrationDensities<G>> {
        Some(self.at(element))
    }
}

impl<const G: usize> DeviceDensities<G> for NoDensity {
    fn device_densities(&self, _element: usize) -> Option<IntegrationDensities<G>> {
        None
    }
}

impl<C, E, const G: usize, const N: usize, R, H> DeviceBlocks for Block<C, E, G, 3, N, N, R, H>
where
    C: FromParameters + Solid,
    E: DeviceElement<G, N> + Sync,
    R: DeviceDensities<G> + Sync,
{
    fn device_blocks(&self, blocks: &mut Vec<DeviceBlock>) {
        let (derivatives, weights) = E::shared();
        let (elements, densities) = (self.elements(), self.density());
        let items = elements.len();
        let workers = setup_workers(items);
        let mut values = vec![0.0; E::VALUES * items];
        // The planes of the values, cut into the chunks that the threads take, so that each
        // chunk of items has its part of every plane.
        let mut chunks = Vec::new();
        chunks.resize_with(items.div_ceil(SETUP_CHUNK), Vec::new);
        for plane in values.chunks_mut(items.max(1)) {
            for (chunk, part) in chunks.iter_mut().zip(plane.chunks_mut(SETUP_CHUNK)) {
                chunk.push(part)
            }
        }
        workers.for_each_chunk(&mut chunks, 1, |chunk, parts| {
            let first = chunk * SETUP_CHUNK;
            for item in first..items.min(first + SETUP_CHUNK) {
                let element_values = elements[item].values();
                assert_eq!(element_values.len(), E::VALUES, "an element has its values");
                for (part, value) in parts[0].iter_mut().zip(element_values) {
                    part[item - first] = value;
                }
            }
        });
        let lumped = collect_items(&workers, items, |item| {
            elements[item].lumped_masses(&densities.device_densities(item)?)
        })
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default();
        let mut masses = vec![0.0; N * lumped.len()];
        for (item, nodal_masses) in lumped.iter().enumerate() {
            for (a, mass) in nodal_masses.iter().enumerate() {
                masses[a * items + item] = mass.value();
            }
        }
        let shear_modulus = self.constitutive_model().shear_modulus();
        let added_squared_frequencies = collect_items(&workers, lumped.len(), |item| {
            elements[item]
                .added_squared_frequency(shear_modulus, &lumped[item])
                .value()
        });
        blocks.push(DeviceBlock {
            kind: E::KIND,
            model: C::NAME,
            parameters: self.constitutive_model().parameters(),
            points: G,
            derivatives,
            weights,
            values_per_item: E::VALUES,
            values,
            layout: DeviceLayout::new(self),
            masses,
            added_squared_frequencies,
        })
    }
}
