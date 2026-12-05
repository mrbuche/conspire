use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{
        nodal::block::Block,
        solid::modal::HyperelasticModes,
        sph::{
            Kernel,
            test::{apply, material, reference, support, volumes},
        },
    },
    math::Quantity,
    sph::Model,
    units::{Density, Rate},
};
use core::f64::consts::PI;

const SIDE: usize = 6;
const LENGTH: f64 = 0.5;
const DENSITY: f64 = 1000.0;
const MODULUS: f64 = 13.0 + 4.0 / 3.0 * 3.0;

fn scale() -> f64 {
    PI * (MODULUS / DENSITY).sqrt() / LENGTH
}

fn lowest(kernel: Kernel, radius: f64, count: usize) -> Vec<f64> {
    let reference = reference(SIDE);
    let block: Block<NeoHookean, Quantity<Density>> = Block::try_from((
        material(),
        Density::kilograms_per_cubic_meter(DENSITY),
        &reference,
        volumes(SIDE),
        support() * radius,
        kernel,
    ))
    .unwrap();
    let model: Model<_, 3> = (block, reference.clone()).into();
    model
        .modes(
            &apply(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                &reference,
            ),
            &model.nodal_lumped_masses(),
            &[],
            Quantity::<Rate>::new(0.01 * scale()),
            count,
        )
        .unwrap()
        .frequencies
        .iter()
        .map(|frequency| frequency.value() / scale())
        .collect()
}

#[test]
fn a_free_cube_has_the_six_rigid_body_modes_and_no_other_zero_energy_mode() {
    [Kernel::WendlandC2, Kernel::CubicSpline]
        .iter()
        .for_each(|&kernel| {
            [0.8, 1.0, 1.4].iter().for_each(|&radius| {
                let frequencies = lowest(kernel, radius, 40);
                assert_eq!(
                    frequencies
                        .iter()
                        .filter(|&&frequency| frequency < 1e-3)
                        .count(),
                    6,
                    "{kernel:?} with a radius of {radius} of 2.5 spacings: {frequencies:?}"
                )
            })
        })
}

/// Not a bound that the method is meant to keep, but the one it keeps now. The lowest elastic
/// mode of a free cube of the same particles in the continuum bond method, which is a tetrahedral
/// mesh of them, is at 0.27 of the scale. A support radius of 2.5 spacings gives modes of the
/// particles at a twentieth of it, which cost a few thousandths of the energy of the elastic ones.
/// The bound is the floor under which the stiffness of a mode would be lost to rounding.
#[test]
fn the_lowest_elastic_modes_of_a_free_cube_are_soft_but_not_at_zero() {
    [
        (Kernel::WendlandC2, 1.0, 0.04),
        (Kernel::WendlandC2, 0.8, 0.15),
    ]
    .iter()
    .for_each(|&(kernel, radius, floor)| {
        let frequencies = lowest(kernel, radius, 40);
        let elastic = frequencies
            .iter()
            .copied()
            .find(|&frequency| frequency >= 1e-3)
            .unwrap();
        assert!(
            elastic > floor,
            "{kernel:?} with a radius of {radius} of 2.5 spacings: {frequencies:?}"
        )
    })
}
