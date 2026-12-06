use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{
        density::DensityField,
        nodal::block::{Block, solid::density::NodalDensities},
        sph::{
            Kernel, ParticleError,
            test::{deformed, material, reference, support, volumes},
        },
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    mechanics::ReferenceCoordinate,
    sph::{ElasticElements, Model},
    units::{Density, Mass, Volume},
};

const LEFT: Quantity<Density> = Density::kilograms_per_cubic_meter(1e3);
const RIGHT: Quantity<Density> = Density::kilograms_per_cubic_meter(3e3);
const SIDE: usize = 5;

fn particle() -> Quantity<Volume> {
    Quantity::new(1e-3)
}

fn field(coordinate: &ReferenceCoordinate) -> Quantity<Density> {
    if coordinate[0].value() < 0.25 {
        LEFT
    } else {
        RIGHT
    }
}

fn block_with<D>(
    density: D,
    kernel: Kernel,
) -> Block<NeoHookean, <D as DensityField>::Resolved<NodalDensities>>
where
    D: DensityField,
{
    Block::try_from((
        material(),
        density,
        &reference(SIDE),
        volumes(SIDE),
        support(),
        kernel,
    ))
    .unwrap()
}

#[test]
fn a_block_of_uniform_density_has_the_mass_of_its_volume() -> Result<(), AssertionError> {
    let volume = particle() * (SIDE * SIDE * SIDE) as f64;
    Assert::default().eq_within_tols(block_with(LEFT, Kernel::default()).mass(), &(LEFT * volume))
}

#[test]
fn a_block_has_the_mass_of_the_density_at_each_particle() -> Result<(), AssertionError> {
    let expected = LEFT * (particle() * 75.0) + RIGHT * (particle() * 50.0);
    Assert::default().eq_within_tols(block_with(field, Kernel::default()).mass(), &expected)
}

#[test]
fn the_lumped_masses_total_the_mass_of_the_block() -> Result<(), AssertionError> {
    [Kernel::WendlandC2, Kernel::CubicSpline]
        .iter()
        .try_for_each(|&kernel| {
            let block = block_with(field, kernel);
            let mass = block.mass();
            let model = Model::from((block, reference(SIDE)));
            let total: Quantity<Mass> = model.nodal_lumped_masses().iter().copied().sum();
            Assert::default().eq_within_tols(total, &mass)
        })
}

#[test]
fn the_kernel_defaults_with_a_density_too() -> Result<(), AssertionError> {
    let reference = reference(SIDE);
    let coordinates = deformed(&reference);
    let defaulted =
        Block::try_from((material(), LEFT, &reference, volumes(SIDE), support())).unwrap();
    let given = block_with(LEFT, Kernel::WendlandC2);
    Assert::default().eq_within_tols(
        &defaulted.nodal_forces(&coordinates)?,
        &given.nodal_forces(&coordinates)?,
    )
}

#[test]
fn the_kernel_is_the_one_that_was_given_with_a_density_too() -> Result<(), AssertionError> {
    let reference = reference(SIDE);
    let coordinates = deformed(&reference);
    let wendland = block_with(LEFT, Kernel::WendlandC2).nodal_forces(&coordinates)?;
    let spline = block_with(LEFT, Kernel::CubicSpline).nodal_forces(&coordinates)?;
    assert!(wendland != spline);
    Ok(())
}

#[test]
fn a_block_with_a_density_that_cannot_be_set_up_is_an_error() {
    let error = |volumes: Vec<Quantity<Volume>>, radius| {
        Block::try_from((material(), LEFT, &reference(SIDE), volumes, radius)).err()
    };
    assert_eq!(
        error(volumes(4), support()),
        Some(ParticleError::Lengths {
            coordinates: 125,
            volumes: 64
        })
    );
    assert_eq!(
        error(volumes(SIDE), Quantity::new(0.0)),
        Some(ParticleError::Radius)
    )
}
