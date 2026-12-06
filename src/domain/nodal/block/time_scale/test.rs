use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{
        Model, NodalCoordinates, NodalReferenceCoordinates,
        nodal::block::Block,
        solid::{elastic::ElasticElements, time_scale::TimeScaleElements},
        time_scale::{largest_eigenvalue, time_scale_from_eigenvalue},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Density, ForcePerLength, Mass},
};

type Solid = Block<NeoHookean, Quantity<Density>>;

fn dense_stiffnesses(
    model: &Model<Solid, 3>,
    coordinates: &NodalCoordinates<3>,
) -> (Vec<Vec<Quantity<ForcePerLength>>>, Vec<Quantity<Mass>>) {
    let stiffnesses = model.nodal_stiffnesses(coordinates).unwrap();
    let masses: Vec<Quantity<Mass>> = model
        .nodal_lumped_masses()
        .iter()
        .flat_map(|&mass| [mass; 3])
        .collect();
    let mut dense = vec![vec![Quantity::<ForcePerLength>::default(); masses.len()]; masses.len()];
    stiffnesses.iter().enumerate().for_each(|(a, row)| {
        row.entries().for_each(|(b, block)| {
            (0..3).for_each(|i| (0..3).for_each(|j| dense[3 * a + i][3 * b + j] = block[i][j]))
        })
    });
    (dense, masses)
}

fn global_time_scale(model: &Model<Solid, 3>, coordinates: &NodalCoordinates<3>) -> f64 {
    let (dense, masses) = dense_stiffnesses(model, coordinates);
    time_scale_from_eigenvalue(largest_eigenvalue(
        masses.len(),
        |row, column| dense[row][column],
        &masses,
    ))
    .in_seconds()
}

pub(crate) fn the_bound_is_not_longer_than_the_time_scale_of_the_assembled_system(
    model: &Model<Solid, 3>,
    reference: &NodalReferenceCoordinates<3>,
    coordinates: &NodalCoordinates<3>,
) {
    let bound = model
        .fastest_time_scale(reference, coordinates)
        .unwrap()
        .in_seconds();
    let exact = global_time_scale(model, coordinates);
    assert!(bound.is_finite() && bound > 0.0);
    assert!(bound <= exact * (1.0 + 1e-8), "{bound} > {exact}");
}

pub(crate) fn the_bound_is_the_largest_row_sum_over_the_mass(
    model: &Model<Solid, 3>,
    reference: &NodalReferenceCoordinates<3>,
    coordinates: &NodalCoordinates<3>,
) -> Result<(), AssertionError> {
    let (dense, masses) = dense_stiffnesses(model, coordinates);
    let rate_squared = dense
        .iter()
        .zip(&masses)
        .map(|(row, mass)| row.iter().map(|entry| entry.value().abs()).sum::<f64>() / mass.value())
        .fold(0.0, f64::max);
    Assert {
        abs_tol: 0.0,
        rel_tol: 1e-12,
        ..Default::default()
    }
    .eq_within_tols(
        model
            .fastest_time_scale(reference, coordinates)
            .unwrap()
            .in_seconds(),
        &(1.0 / rate_squared.sqrt()),
    )
}

pub(crate) fn the_bound_scales_with_the_square_root_of_the_density(
    block: impl Fn(f64, Quantity<Density>) -> Solid,
    density: Quantity<Density>,
    reference: &NodalReferenceCoordinates<3>,
    coordinates: &NodalCoordinates<3>,
) -> Result<(), AssertionError> {
    let scaled = |density: Quantity<Density>| {
        block(1.0, density)
            .fastest_time_scale(reference, coordinates)
            .unwrap()
            .in_seconds()
    };
    let ratio = scaled(density * 4.0) / scaled(density);
    Assert {
        abs_tol: 1e-6,
        rel_tol: 1e-6,
        ..Default::default()
    }
    .eq_within_tols(ratio, &2.0)
}

pub(crate) fn a_stiffer_body_is_faster(
    block: impl Fn(f64, Quantity<Density>) -> Solid,
    density: Quantity<Density>,
    reference: &NodalReferenceCoordinates<3>,
    coordinates: &NodalCoordinates<3>,
) {
    let stiff = |factor: f64| {
        block(factor, density)
            .fastest_time_scale(reference, coordinates)
            .unwrap()
            .in_seconds()
    };
    assert!(stiff(4.0) < stiff(1.0));
}

macro_rules! time_scale_tests {
    ($model:path, $block:path, $density:path, $reference:path, $coordinates:path) => {
        use $crate::domain::nodal::block::time_scale::test as shared;
        use $crate::math::assert::AssertionError;
        #[test]
        fn the_bound_is_not_longer_than_the_time_scale_of_the_assembled_system() {
            shared::the_bound_is_not_longer_than_the_time_scale_of_the_assembled_system(
                &$model(),
                &$reference(),
                &$coordinates(),
            )
        }
        #[test]
        fn the_bound_is_the_largest_row_sum_over_the_mass() -> Result<(), AssertionError> {
            shared::the_bound_is_the_largest_row_sum_over_the_mass(
                &$model(),
                &$reference(),
                &$coordinates(),
            )
        }
        #[test]
        fn the_bound_scales_with_the_square_root_of_the_density() -> Result<(), AssertionError> {
            shared::the_bound_scales_with_the_square_root_of_the_density(
                $block,
                $density(),
                &$reference(),
                &$coordinates(),
            )
        }
        #[test]
        fn a_stiffer_body_is_faster() {
            shared::a_stiffer_body_is_faster($block, $density(), &$reference(), &$coordinates())
        }
    };
}

#[cfg(feature = "cbm")]
mod cbm {
    use super::Solid;
    use crate::{
        cbm::{Model, NodalCoordinates, NodalReferenceCoordinates},
        constitutive::solid::hyperelastic::NeoHookean,
        geometry::mesh::PrimitiveConnectivity,
        math::Quantity,
        units::{Density, Stress},
    };

    const COORDINATES: [[f64; 3]; 5] = [
        [0.1, 0.2, 0.0],
        [1.3, 0.1, 0.2],
        [0.2, 0.9, 0.1],
        [0.3, 0.4, 1.2],
        [1.5, 1.4, 1.3],
    ];

    fn density() -> Quantity<Density> {
        Density::kilograms_per_cubic_meter(7.8e3)
    }

    fn reference() -> NodalReferenceCoordinates<3> {
        COORDINATES.into()
    }

    fn coordinates() -> NodalCoordinates<3> {
        COORDINATES.into()
    }

    fn connectivity() -> PrimitiveConnectivity<3, 4> {
        vec![[0, 1, 2, 3], [1, 2, 3, 4]].into()
    }

    fn block(stiffness: f64, density: Quantity<Density>) -> Solid {
        Solid::from((
            NeoHookean {
                shear_modulus: Stress::pascals(3.0e9 * stiffness),
                bulk_modulus: Stress::pascals(13.0e9 * stiffness),
            },
            density,
            connectivity(),
            &reference(),
        ))
    }

    fn model() -> Model<Solid, 3> {
        (block(1.0, density()), reference()).into()
    }

    time_scale_tests!(model, block, density, reference, coordinates);
}

#[cfg(feature = "sph")]
mod sph {
    use super::Solid;
    use crate::{
        constitutive::solid::hyperelastic::NeoHookean,
        domain::{
            Model, NodalCoordinates, NodalReferenceCoordinates,
            sph::test::{apply, reference as lattice, support, volumes},
        },
        math::Quantity,
        units::{Density, Stress},
    };

    const SIDE: usize = 4;

    fn density() -> Quantity<Density> {
        Density::kilograms_per_cubic_meter(1000.0)
    }

    fn reference() -> NodalReferenceCoordinates<3> {
        lattice(SIDE)
    }

    fn coordinates() -> NodalCoordinates<3> {
        apply(
            [[1.2, 0.1, 0.0], [0.0, 0.9, 0.05], [0.0, 0.0, 1.1]],
            &reference(),
        )
    }

    fn block(stiffness: f64, density: Quantity<Density>) -> Solid {
        Solid::try_from((
            NeoHookean {
                shear_modulus: Stress::pascals(3.0 * stiffness),
                bulk_modulus: Stress::pascals(13.0 * stiffness),
            },
            density,
            &reference(),
            volumes(SIDE),
            support(),
        ))
        .unwrap()
    }

    fn model() -> Model<Solid, 3> {
        (block(1.0, density()), reference()).into()
    }

    time_scale_tests!(model, block, density, reference, coordinates);
}
