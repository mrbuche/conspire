use super::{DiffusionElements, NodalFields};
use crate::{
    constitutive::{ConstitutiveError, thermal::conduction::Fourier},
    domain::{
        block::{Items, diffusion::DiffusionItems},
        element::diffusion::DiffusionElement,
    },
    math::{
        Hessian, Quantity, Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Power, PowerPerLengthTemperature, PowerPerTemperature, PowerTemperature, Temperature},
};

#[derive(Debug)]
struct Scaled(Scalar);

impl Scaled {
    fn check(&self) -> Result<(), ConstitutiveError> {
        if self.0 < 0.0 {
            Err(ConstitutiveError::MaximumExtensibility)
        } else {
            Ok(())
        }
    }
}

impl DiffusionElement<Fourier> for Scaled {
    type Fields = Vec<Quantity<Temperature>>;
    type Forces = Vec<Quantity<Power>>;
    type Stiffnesses = Vec<Vec<Quantity<PowerPerTemperature>>>;
    type Error = ConstitutiveError;
    fn potential(
        &self,
        _constitutive_model: &Fourier,
        nodal_fields: &Self::Fields,
    ) -> Result<Quantity<PowerTemperature>, ConstitutiveError> {
        self.check()?;
        Ok(Quantity::new(
            self.0
                * nodal_fields
                    .iter()
                    .map(|field| field.value())
                    .sum::<Scalar>(),
        ))
    }
    fn nodal_forces(
        &self,
        _constitutive_model: &Fourier,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Forces, ConstitutiveError> {
        self.check()?;
        Ok(nodal_fields
            .iter()
            .map(|field| Quantity::new(self.0 * field.value()))
            .collect())
    }
    fn nodal_stiffnesses(
        &self,
        _constitutive_model: &Fourier,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Stiffnesses, ConstitutiveError> {
        self.check()?;
        Ok(nodal_fields
            .iter()
            .map(|field_a| {
                nodal_fields
                    .iter()
                    .map(|field_b| Quantity::new(self.0 * (field_a.value() + field_b.value())))
                    .collect()
            })
            .collect())
    }
}

#[derive(Debug)]
struct Chain {
    model: Fourier,
    items: [Scaled; 2],
    nodes: [[usize; 2]; 2],
}

impl Chain {
    fn new() -> Self {
        Self::with_scales(1.0, 10.0)
    }
    fn with_scales(first: Scalar, second: Scalar) -> Self {
        Self {
            model: Fourier {
                thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(1.0),
            },
            items: [Scaled(first), Scaled(second)],
            nodes: [[0, 1], [1, 2]],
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

impl DiffusionItems for Chain {
    type Model = Fourier;
    type Item = Scaled;
    fn model(&self) -> &Fourier {
        &self.model
    }
    fn item(&self, item: usize) -> &Scaled {
        &self.items[item]
    }
    fn with_fields<T>(
        &self,
        item: usize,
        nodal_fields: &NodalFields<Power>,
        function: impl FnOnce(&Vec<Quantity<Temperature>>) -> T,
    ) -> T {
        function(
            &self.nodes[item]
                .iter()
                .map(|&node| nodal_fields[node])
                .collect(),
        )
    }
}

fn fields() -> NodalFields<Power> {
    [1.0, 2.0, 4.0]
        .into_iter()
        .map(Quantity::<Temperature>::new)
        .collect()
}

#[test]
fn the_potential_is_the_sum_of_the_items_each_of_its_own_fields() -> Result<(), AssertionError> {
    Assert::eq(Chain::new().potential(&fields())?.value(), &63.0)
}

#[test]
fn the_forces_of_an_item_are_added_at_its_own_nodes() -> Result<(), AssertionError> {
    let forces = Chain::new().nodal_forces(&fields())?;
    [1.0, 22.0, 40.0]
        .iter()
        .enumerate()
        .try_for_each(|(node, expected)| Assert::eq(forces[node].value(), expected))
}

#[test]
fn the_stiffnesses_of_an_item_are_added_between_its_own_nodes() -> Result<(), AssertionError> {
    let stiffnesses = Chain::new().nodal_stiffnesses(&fields())?;
    [
        (0, 0, 2.0),
        (0, 1, 3.0),
        (1, 0, 3.0),
        (1, 1, 44.0),
        (1, 2, 60.0),
        (2, 1, 60.0),
        (2, 2, 80.0),
    ]
    .iter()
    .try_for_each(|&(row, column, expected)| Assert::eq(stiffnesses.entry(row, column), &expected))
}

#[test]
fn an_error_is_located_at_the_item_that_failed() {
    let chain = Chain::with_scales(1.0, -1.0);
    assert_eq!(chain.potential(&fields()).err().unwrap().item, Some(1));
    assert_eq!(chain.nodal_forces(&fields()).err().unwrap().item, Some(1));
    assert_eq!(
        chain.nodal_stiffnesses(&fields()).err().unwrap().item,
        Some(1)
    );
    let chain = Chain::with_scales(-1.0, 1.0);
    assert_eq!(chain.potential(&fields()).err().unwrap().item, Some(0));
    assert_eq!(chain.nodal_forces(&fields()).err().unwrap().item, Some(0));
    assert_eq!(
        chain.nodal_stiffnesses(&fields()).err().unwrap().item,
        Some(0)
    );
}
