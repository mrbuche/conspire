use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::qmm::test::cube,
    domain::{
        Model, NodalCoordinates,
        qmm::{Discretization, Support, block::Block},
        solid::{mass::InertialMass, modal::HyperelasticModes},
    },
    math::{Quantity, Tensor},
    units::{Density, Rate, Stress},
};

const DENSITY: f64 = 7.8e3;
const MODULUS: f64 = 13.0e9 + 4.0 / 3.0 * 3.0e9;

type B = Block<NeoHookean, Quantity<Density>>;

fn scale() -> f64 {
    (MODULUS / DENSITY).sqrt()
}

fn discretization() -> Discretization {
    let support = |spacing, reach| Support {
        spacing: Quantity::new(spacing),
        reach,
    };
    Discretization::new(&cube(8), support(0.4, 2.6), support(0.2, 3.6), 3, 1).unwrap()
}

fn reference() -> NodalCoordinates<3> {
    discretization()
        .coordinates()
        .iter()
        .map(|coordinate| [0, 1, 2].map(|c| coordinate[c].value()))
        .collect::<Vec<_>>()
        .into()
}

fn model() -> Model<B, 3> {
    let discretization = discretization();
    let coordinates = discretization.coordinates().clone();
    (
        Block::from((
            NeoHookean {
                shear_modulus: Stress::pascals(3.0e9),
                bulk_modulus: Stress::pascals(13.0e9),
            },
            discretization,
        ))
        .with_density(Density::kilograms_per_cubic_meter(DENSITY)),
        coordinates,
    )
        .into()
}

fn lowest(masses: &impl InertialMass<3>, count: usize) -> Vec<f64> {
    model()
        .modes(
            &reference(),
            masses,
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

fn rigid(frequencies: &[f64]) -> usize {
    frequencies
        .iter()
        .filter(|&&frequency| frequency < 1e-3)
        .count()
}

#[test]
fn a_free_body_has_the_six_rigid_body_modes_with_consistent_masses() {
    let frequencies = lowest(&model().nodal_masses(), 12);
    assert_eq!(rigid(&frequencies), 6, "{frequencies:?}");
}

#[test]
fn a_free_body_has_the_six_rigid_body_modes_with_lumped_masses() {
    let frequencies = lowest(&model().nodal_lumped_masses(), 12);
    assert_eq!(rigid(&frequencies), 6, "{frequencies:?}");
}

#[test]
fn the_lowest_elastic_mode_with_consistent_masses_is_of_the_order_of_the_scale() {
    let frequencies = lowest(&model().nodal_masses(), 12);
    assert!(
        frequencies[6] > 0.8 && frequencies[6] < 1.3,
        "{frequencies:?}"
    );
}

mod planar {
    use super::*;
    use crate::domain::qmm::Planar;
    use crate::{constitutive::solid::PlaneStrain, domain::qmm::test::square};

    #[test]
    fn a_free_body_in_plane_strain_has_the_three_rigid_body_modes() {
        let support = |spacing, reach| Support {
            spacing: Quantity::new(spacing),
            reach,
        };
        let discretization = Planar::new(
            &square(16),
            Quantity::new(0.5),
            support(0.3, 2.6),
            support(0.15, 3.6),
            3,
            1,
        )
        .unwrap();
        let coordinates = discretization.coordinates().clone();
        let reference: NodalCoordinates<2> = coordinates
            .iter()
            .map(|coordinate| [0, 1].map(|c| coordinate[c].value()))
            .collect::<Vec<_>>()
            .into();
        let model: Model<_, 2> = (
            Block::from((
                PlaneStrain(NeoHookean {
                    shear_modulus: Stress::pascals(3.0e9),
                    bulk_modulus: Stress::pascals(13.0e9),
                }),
                discretization,
            ))
            .with_density(Density::kilograms_per_cubic_meter(DENSITY)),
            coordinates,
        )
            .into();
        let frequencies: Vec<f64> = model
            .modes(
                &reference,
                &model.nodal_masses(),
                &[],
                Quantity::<Rate>::new(0.01 * scale()),
                8,
            )
            .unwrap()
            .frequencies
            .iter()
            .map(|frequency| frequency.value() / scale())
            .collect();
        assert_eq!(rigid(&frequencies), 3, "{frequencies:?}");
    }
}
