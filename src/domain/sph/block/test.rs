use crate::{
    constitutive::solid::hyperelastic::{Hyperelastic, NeoHookean},
    domain::{
        NodalCoordinates,
        nodal::block::Block,
        sph::{
            Kernel, ParticleError,
            test::{GENERAL, SPACING, apply, deformed, material, reference, support, volumes},
        },
    },
    math::{
        Current, EPSILON, Quantity, Tensor, TensorArray, TensorRank1, TensorRank2,
        assert::{Assert, AssertionError, perturbation},
    },
    mechanics::DeformationGradient,
    sph::{ElasticElements, HyperelasticElements, NodalStiffnessesSolid, SolidElements},
    units::{Length, Volume},
};

const KERNELS: [Kernel; 2] = [Kernel::WendlandC2, Kernel::CubicSpline];
fn block(side: usize, kernel: Kernel) -> Block<NeoHookean> {
    Block::try_from((
        material(),
        &reference(side),
        volumes(side),
        support(),
        kernel,
    ))
    .unwrap()
}

fn tolerance(value: f64) -> Assert {
    Assert {
        abs_tol: value,
        rel_tol: value,
        ..Default::default()
    }
}

#[test]
fn the_kernel_defaults_to_the_wendland_one() -> Result<(), AssertionError> {
    let reference = reference(5);
    let coordinates = deformed(&reference);
    let defaulted = Block::try_from((material(), &reference, volumes(5), support())).unwrap();
    let given = block(5, Kernel::WendlandC2);
    tolerance(1e-14).eq_within_tols(
        &defaulted.nodal_forces(&coordinates)?,
        &given.nodal_forces(&coordinates)?,
    )
}

#[test]
fn the_kernel_is_the_one_that_was_given() -> Result<(), AssertionError> {
    let reference = reference(5);
    let coordinates = deformed(&reference);
    let wendland = block(5, Kernel::WendlandC2).nodal_forces(&coordinates)?;
    let spline = block(5, Kernel::CubicSpline).nodal_forces(&coordinates)?;
    let difference = wendland
        .iter()
        .zip(spline.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(
            Quantity::<crate::units::Force>::new(0.0),
            |largest, norm| {
                if norm > largest { norm } else { largest }
            },
        );
    assert!(difference > Quantity::new(1e-6));
    Ok(())
}

#[test]
fn a_block_that_cannot_be_set_up_is_an_error_and_not_a_panic() {
    let reference = reference(5);
    let result = |volumes: Vec<Quantity<Volume>>, radius: Quantity<Length>| {
        Block::try_from((material(), &reference, volumes, radius)).err()
    };
    assert_eq!(
        result(volumes(4), support()),
        Some(ParticleError::Lengths {
            coordinates: 125,
            volumes: 64
        })
    );
    assert_eq!(
        result(volumes(5), Quantity::new(0.0)),
        Some(ParticleError::Radius)
    );
    assert_eq!(
        result(volumes(5), Quantity::new(1.5 * SPACING)),
        None,
        "a radius of one and a half spacings reaches the 18 nearest neighbors, which span space"
    );
    assert_eq!(
        result(volumes(5), Quantity::new(0.5 * SPACING)),
        Some(ParticleError::Singular(0))
    )
}

#[test]
fn a_linear_map_has_its_deformation_gradient_at_every_particle() -> Result<(), AssertionError> {
    let reference = reference(6);
    let coordinates = apply(GENERAL, &reference);
    let expected = DeformationGradient::from(GENERAL);
    KERNELS.iter().try_for_each(|&kernel| {
        block(6, kernel)
            .deformation_gradients(&coordinates)
            .iter()
            .try_for_each(|found| tolerance(1e-9).eq_within_tols(found, &expected))
    })
}

#[test]
fn the_energy_of_a_linear_map_is_the_energy_density_times_the_volume() -> Result<(), AssertionError>
{
    let reference = reference(6);
    let coordinates = apply(GENERAL, &reference);
    let density = material()
        .helmholtz_free_energy_density(&DeformationGradient::from(GENERAL))
        .unwrap();
    let volume: Quantity<Volume> = volumes(6).iter().sum();
    KERNELS.iter().try_for_each(|&kernel| {
        tolerance(1e-9).eq_within_tols(
            block(6, kernel).helmholtz_free_energy(&coordinates)?,
            &(density * volume),
        )
    })
}

#[test]
fn the_energy_does_not_change_when_the_particles_are_rotated() -> Result<(), AssertionError> {
    let reference = reference(5);
    let coordinates = deformed(&reference);
    let (sine, cosine) = (0.7_f64).sin_cos();
    let rotation = TensorRank2::<3, Current, Current>::from([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    let rotated: NodalCoordinates<3> = coordinates
        .iter()
        .map(|coordinate| &rotation * coordinate)
        .collect();
    let block = block(5, Kernel::default());
    tolerance(1e-10).eq_within_tols(
        block.helmholtz_free_energy(&rotated)?,
        &block.helmholtz_free_energy(&coordinates)?,
    )
}

#[test]
fn the_forces_on_the_particles_sum_to_zero() -> Result<(), AssertionError> {
    let reference = reference(5);
    let coordinates = deformed(&reference);
    KERNELS.iter().try_for_each(|&kernel| {
        let forces = block(5, kernel).nodal_forces(&coordinates)?;
        let total = forces
            .iter()
            .sum::<TensorRank1<3, Current, crate::units::Force>>();
        tolerance(1e-12).eq_within_tols(&total, &TensorRank1::zero())
    })
}

#[test]
fn the_particles_far_from_the_boundary_are_in_equilibrium_under_a_linear_map()
-> Result<(), AssertionError> {
    let side = 13;
    let reference = reference(side);
    let coordinates = apply(GENERAL, &reference);
    let block = block(side, Kernel::default());
    let forces = block.nodal_forces(&coordinates)?;
    let index = |i: usize, j: usize, k: usize| i + side * (j + side * k);
    let zero = TensorRank1::zero();
    (5..=7).try_for_each(|i| {
        (5..=7).try_for_each(|j| {
            (5..=7)
                .try_for_each(|k| tolerance(1e-12).eq_within_tols(&forces[index(i, j, k)], &zero))
        })
    })?;
    assert!(forces[index(0, 0, 0)].norm() > Quantity::new(1e-6));
    Ok(())
}

#[test]
fn the_forces_and_stiffnesses_are_those_of_the_energy() -> Result<(), AssertionError> {
    let side = 4;
    let reference = reference(side);
    let coordinates = deformed(&reference);
    let block = block(side, Kernel::default());
    let nodal_stiffnesses = block.nodal_stiffnesses(&coordinates)?;
    let number_of_nodes = reference.len();
    let mut finite_difference = NodalStiffnessesSolid::<3>::zero(number_of_nodes);
    (0..number_of_nodes).for_each(|node_b| {
        (0..3).for_each(|j| {
            let mut perturbed = coordinates.clone();
            perturbed[node_b][j] += perturbation::<Length>(0.5 * EPSILON);
            let forces_plus = block.nodal_forces(&perturbed).unwrap();
            perturbed[node_b][j] -= perturbation::<Length>(EPSILON);
            let forces_minus = block.nodal_forces(&perturbed).unwrap();
            (0..number_of_nodes).for_each(|node_a| {
                (0..3).for_each(|i| {
                    finite_difference[node_a][node_b][i][j] = (forces_plus[node_a][i]
                        - forces_minus[node_a][i])
                        / perturbation::<Length>(EPSILON);
                })
            })
        })
    });
    Assert::default().eq_within_fd_tol(&nodal_stiffnesses, &finite_difference)
}
