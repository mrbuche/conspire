use super::{LumpedItems, ReferenceItems, VolumeItems};
use crate::{
    domain::{
        NodalReferenceCoordinates,
        block::Items,
        element::lumped::{LumpedElement, VolumeElement},
        solid::mass::{LumpedMassElements, NodalLumpedMasses},
        thermal::capacity::{LumpedHeatCapacityElements, NodalLumpedHeatCapacities},
        volume::{NodalVolumeElements, NodalVolumes},
    },
    math::{
        Quantity, Scalar,
        assert::{Assert, AssertionError},
    },
    mechanics::ReferenceCoordinate,
    units::{Density, HeatCapacity, Mass, Volume, VolumetricHeatCapacity},
};

#[derive(Debug)]
struct Scaled(Scalar);

impl LumpedElement<Density> for Scaled {
    type Coordinates = Vec<Scalar>;
    type Properties = Quantity<Density>;
    type Lumped = Vec<Quantity<Mass>>;
    fn nodal_lumped(&self, density: &Self::Properties, x: &Self::Coordinates) -> Self::Lumped {
        x.iter()
            .map(|x| Quantity::new(self.0 * density.value() * x))
            .collect()
    }
}

impl LumpedElement<VolumetricHeatCapacity> for Scaled {
    type Coordinates = Vec<Scalar>;
    type Properties = Quantity<VolumetricHeatCapacity>;
    type Lumped = Vec<Quantity<HeatCapacity>>;
    fn nodal_lumped(&self, capacity: &Self::Properties, x: &Self::Coordinates) -> Self::Lumped {
        x.iter()
            .map(|x| Quantity::new(self.0 * capacity.value() * x))
            .collect()
    }
}

impl VolumeElement for Scaled {
    type Coordinates = Vec<Scalar>;
    fn for_each_sample(
        &self,
        x: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate, Quantity<Volume>),
    ) {
        let position = ReferenceCoordinate::from([x[0], 0.0, 0.0]);
        x.iter()
            .enumerate()
            .for_each(|(node, x)| sample(node, &position, Quantity::new(self.0 * x)))
    }
}

#[derive(Debug)]
struct Chain {
    items: [Scaled; 2],
    nodes: [[usize; 2]; 2],
    receiving: [[usize; 2]; 2],
    densities: [Scalar; 2],
    capacities: [Scalar; 2],
}

impl Chain {
    fn new() -> Self {
        Self {
            items: [Scaled(1.0), Scaled(2.0)],
            nodes: [[0, 1], [1, 2]],
            receiving: [[2, 0], [1, 2]],
            densities: [1.0, 10.0],
            capacities: [100.0, 1000.0],
        }
    }
}

impl Items for Chain {
    fn number_of_items(&self) -> usize {
        self.items.len()
    }
    fn nodes_of(&self, item: usize) -> &[usize] {
        &self.nodes[item]
    }
}

impl ReferenceItems for Chain {
    type Coordinates = Vec<Scalar>;
    fn with_reference_coordinates<T>(
        &self,
        item: usize,
        reference_coordinates: &NodalReferenceCoordinates<3>,
        function: impl FnOnce(&Vec<Scalar>) -> T,
    ) -> T {
        function(
            &self.nodes[item]
                .iter()
                .map(|&node| reference_coordinates[node][0].value())
                .collect(),
        )
    }
    fn lumped_nodes_of(&self, item: usize) -> impl AsRef<[usize]> {
        &self.receiving[item]
    }
}

impl LumpedItems<Density> for Chain {
    type Item = Scaled;
    fn item(&self, item: usize) -> &Scaled {
        &self.items[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<Density> {
        Quantity::new(self.densities[item])
    }
}

impl LumpedItems<VolumetricHeatCapacity> for Chain {
    type Item = Scaled;
    fn item(&self, item: usize) -> &Scaled {
        &self.items[item]
    }
    fn properties_of(&self, item: usize) -> Quantity<VolumetricHeatCapacity> {
        Quantity::new(self.capacities[item])
    }
}

impl VolumeItems for Chain {
    type Item = Scaled;
    fn item(&self, item: usize) -> &Scaled {
        &self.items[item]
    }
}

fn reference_coordinates() -> NodalReferenceCoordinates<3> {
    vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]].into()
}

#[test]
fn the_masses_of_an_item_go_to_the_nodes_it_lumps_at() -> Result<(), AssertionError> {
    let mut masses = NodalLumpedMasses::zero(3);
    Chain::new().nodal_lumped_masses_into(&reference_coordinates(), &mut masses);
    [2.0, 40.0, 81.0]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| Assert::eq(masses[node].value(), expected))
}

#[test]
fn the_heat_capacities_of_an_item_go_to_the_nodes_it_lumps_at() -> Result<(), AssertionError> {
    let mut capacities = NodalLumpedHeatCapacities::zero(3);
    Chain::new().nodal_lumped_heat_capacities_into(&reference_coordinates(), &mut capacities);
    [200.0, 4000.0, 8100.0]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| Assert::eq(capacities[node].value(), expected))
}

#[test]
fn the_samples_of_an_item_are_those_of_its_own_coordinates_at_the_nodes_it_lumps_at()
-> Result<(), AssertionError> {
    let mut samples = vec![];
    Chain::new().for_each_sample(&reference_coordinates(), &mut |node, position, volume| {
        samples.push((node, position[0].value(), volume.value()))
    });
    let expected = [(2, 1.0, 1.0), (0, 1.0, 2.0), (1, 2.0, 4.0), (2, 2.0, 8.0)];
    assert_eq!(samples.len(), expected.len());
    samples.iter().zip(&expected).try_for_each(
        |(&(node, position, volume), &(node_, position_, volume_))| {
            assert_eq!(node, node_);
            Assert::eq(position, &position_)?;
            Assert::eq(volume, &volume_)
        },
    )
}

#[test]
fn the_volumes_of_the_samples_of_a_node_add_up_to_its_volume() -> Result<(), AssertionError> {
    let mut volumes = NodalVolumes::zero(3);
    Chain::new().nodal_volumes_into(&reference_coordinates(), &mut volumes);
    [2.0, 4.0, 9.0]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| Assert::eq(volumes[node].value(), expected))
}
