use crate::{
    domain::item::lumped::LumpedItem,
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement,
        linear::{Hexahedron, Pyramid, Tetrahedron},
        solid::mass::{
            DiagonallyScaledMassFiniteElement, ElementNodalLumpedMasses, ElementNodalMasses,
            IntegrationDensities, MassFiniteElement,
        },
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Density, Mass, Volume},
};

const DENSITY: Quantity<Density> = Density::kilograms_per_cubic_meter(7.8e3);

fn tetrahedron_coordinates() -> ElementNodalReferenceCoordinates<4> {
    ElementNodalReferenceCoordinates::from([
        [0.1, 0.2, 0.0],
        [1.3, 0.1, 0.2],
        [0.2, 0.9, 0.1],
        [0.3, 0.4, 1.2],
    ])
}

fn hexahedron_coordinates() -> ElementNodalReferenceCoordinates<8> {
    ElementNodalReferenceCoordinates::from([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 3.0],
        [2.0, 0.0, 3.0],
        [2.0, 1.0, 3.0],
        [0.0, 1.0, 3.0],
    ])
}

fn uniform<const G: usize>() -> IntegrationDensities<G> {
    [DENSITY; G].into()
}

fn varying() -> IntegrationDensities<4> {
    [
        Density::kilograms_per_cubic_meter(1e3),
        Density::kilograms_per_cubic_meter(2e3),
        Density::kilograms_per_cubic_meter(3e3),
        Density::kilograms_per_cubic_meter(4e3),
    ]
    .into()
}

mod consistent {
    use super::*;
    #[test]
    fn matches_the_closed_form_on_a_tetrahedron() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        let mass = DENSITY * element.volume();
        let expected: ElementNodalMasses<4> = (0..4)
            .map(|a| {
                (0..4)
                    .map(|b| mass * (if a == b { 2.0 } else { 1.0 } / 20.0))
                    .collect()
            })
            .collect();
        let masses = element.nodal_masses(&uniform());
        Assert::default().eq_within_tols(&masses, &expected)?;
        let total = masses
            .iter()
            .flat_map(|row| row.iter().copied())
            .sum::<Quantity<Mass>>();
        Assert::default().eq_within_tols(total, &mass)
    }
    mod quadrilateral {
        use super::*;
        use crate::{
            fem::element::planar::{PlanarElementNodalReferenceCoordinates, Quadrilateral},
            units::Length,
        };
        const THICKNESS: f64 = 0.5;
        fn quadrilateral(coordinates: [[f64; 2]; 4]) -> Quadrilateral {
            (
                PlanarElementNodalReferenceCoordinates::<4>::from(coordinates),
                Quantity::<Length>::new(THICKNESS),
            )
                .into()
        }
        fn distorted() -> [[f64; 2]; 4] {
            [[0.1, 0.0], [1.7, 0.3], [1.4, 1.2], [-0.2, 0.9]]
        }
        #[test]
        fn matches_the_closed_form_on_a_rectangle() -> Result<(), AssertionError> {
            let element = quadrilateral([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]);
            let mass = DENSITY * Volume::cubic_meters(2.0 * THICKNESS);
            let expected: ElementNodalMasses<4> = (0..4_usize)
                .map(|a| {
                    (0..4_usize)
                        .map(|b| {
                            mass * match a.abs_diff(b) {
                                0 => 4.0 / 36.0,
                                2 => 1.0 / 36.0,
                                _ => 2.0 / 36.0,
                            }
                        })
                        .collect()
                })
                .collect();
            Assert::default().eq_within_tols(element.nodal_masses(&uniform()), &expected)
        }
        #[test]
        fn is_symmetric_and_totals_the_mass_on_a_distorted_quadrilateral()
        -> Result<(), AssertionError> {
            let element = quadrilateral(distorted());
            let masses = element.nodal_masses(&varying());
            (0..4).try_for_each(|a| {
                (0..4)
                    .try_for_each(|b| Assert::default().eq_within_tols(masses[a][b], &masses[b][a]))
            })?;
            let expected = varying()
                .iter()
                .zip(element.integration_weights())
                .map(|(density, integration_weight)| density * integration_weight)
                .sum::<Quantity<Mass>>();
            Assert::default().eq_within_tols(
                masses
                    .iter()
                    .flat_map(|row| row.iter().copied())
                    .sum::<Quantity<Mass>>(),
                &expected,
            )
        }
        #[test]
        fn its_row_sums_are_the_lumped_masses() -> Result<(), AssertionError> {
            let element = quadrilateral(distorted());
            let row_sums: ElementNodalLumpedMasses<4> = element
                .nodal_masses(&varying())
                .iter()
                .map(|row| row.iter().copied().sum::<Quantity<Mass>>())
                .collect();
            Assert::default().eq_within_tols(
                LumpedItem::<Density>::nodal_lumped(
                    &element,
                    &varying(),
                    &PlanarElementNodalReferenceCoordinates::<4>::from(distorted()),
                ),
                &row_sums,
            )
        }
        #[test]
        fn is_positive_definite_on_a_distorted_quadrilateral() {
            let masses = quadrilateral(distorted()).nodal_masses(&varying());
            let mut lower = [[0.0_f64; 4]; 4];
            (0..4).for_each(|i| {
                (0..=i).for_each(|j| {
                    let sum = masses[i][j].value()
                        - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
                    if i == j {
                        assert!(sum > 0.0, "pivot {i} is {sum}");
                        lower[i][i] = sum.sqrt()
                    } else {
                        lower[i][j] = sum / lower[j][j]
                    }
                })
            })
        }
    }
}

mod consistent_three_dimensions {
    use super::*;
    use crate::{
        fem::element::{
            linear::Wedge, quadratic::Hexahedron as QuadraticHexahedron,
            serendipity::Hexahedron as SerendipityHexahedron,
        },
        math::Scalar,
    };
    use core::array::from_fn;

    const BOX: [Scalar; 3] = [2.0, 1.0, 3.0];

    fn boxed<F, const G: usize, const N: usize>() -> [[Scalar; 3]; N]
    where
        F: FiniteElement<G, 3, N, N>,
    {
        let reference = F::parametric_reference();
        from_fn(|node| {
            let xi: [Scalar; 3] = reference[node].clone().into();
            from_fn(|i| 0.5 * (xi[i] + 1.0) * BOX[i])
        })
    }

    fn prism<const N: usize>(reference: [[Scalar; 3]; N]) -> [[Scalar; 3]; N] {
        reference
            .map(|[xi_1, xi_2, xi_3]| [BOX[0] * xi_1, BOX[1] * xi_2, 0.5 * (xi_3 + 1.0) * BOX[2]])
    }

    fn masses<F, const G: usize, const N: usize>(
        coordinates: [[Scalar; 3]; N],
    ) -> ElementNodalMasses<N>
    where
        F: MassFiniteElement<G, 3, N, N> + From<ElementNodalReferenceCoordinates<N>>,
    {
        F::from(ElementNodalReferenceCoordinates::from(coordinates)).nodal_masses(&uniform())
    }

    fn check<const N: usize>(
        masses: &ElementNodalMasses<N>,
        coordinates: &[[Scalar; 3]; N],
        volume: Scalar,
        f: impl Fn([Scalar; 3]) -> Scalar,
        integral_of_f_squared: Scalar,
    ) -> Result<(), AssertionError> {
        (0..N).try_for_each(|a| {
            (0..N).try_for_each(|b| Assert::default().eq_within_tols(masses[a][b], &masses[b][a]))
        })?;
        let form = |values: [Scalar; N]| {
            (0..N)
                .flat_map(|a| (0..N).map(move |b| (a, b)))
                .map(|(a, b)| values[a] * masses[a][b].value() * values[b])
                .sum::<Scalar>()
        };
        let density = DENSITY.value();
        Assert::default().eq_within_tols(form([1.0; N]), &(density * volume))?;
        Assert::default().eq_within_tols(
            form(coordinates.map(&f)),
            &(density * integral_of_f_squared),
        )?;
        let mut lower = vec![vec![0.0_f64; N]; N];
        (0..N).for_each(|i| {
            (0..=i).for_each(|j| {
                let sum = masses[i][j].value()
                    - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<Scalar>();
                if i == j {
                    assert!(sum > 0.0, "pivot {i} is {sum}");
                    lower[i][i] = sum.sqrt()
                } else {
                    lower[i][j] = sum / lower[j][j]
                }
            })
        });
        Ok(())
    }

    fn over_the_box([i, j, k]: [i32; 3]) -> Scalar {
        BOX[0].powi(i + 1) / (i + 1) as Scalar * BOX[1].powi(j + 1) / (j + 1) as Scalar
            * BOX[2].powi(k + 1)
            / (k + 1) as Scalar
    }

    #[test]
    fn a_linear_hexahedron() -> Result<(), AssertionError> {
        let coordinates = boxed::<Hexahedron, 8, 8>();
        check(
            &masses::<Hexahedron, 8, 8>(coordinates),
            &coordinates,
            6.0,
            |[x, y, z]| x * y * z,
            over_the_box([2, 2, 2]),
        )
    }

    #[test]
    fn a_linear_hexahedron_matches_the_closed_form() -> Result<(), AssertionError> {
        let element = Hexahedron::from(hexahedron_coordinates());
        let mass = DENSITY * element.volume();
        let reference = Hexahedron::parametric_reference();
        let expected: ElementNodalMasses<8> = (0..8)
            .map(|a| {
                (0..8)
                    .map(|b| {
                        mass * (0..3)
                            .map(|i| {
                                if reference[a][i] == reference[b][i] {
                                    1.0 / 3.0
                                } else {
                                    1.0 / 6.0
                                }
                            })
                            .product::<Scalar>()
                    })
                    .collect()
            })
            .collect();
        Assert::default().eq_within_tols(element.nodal_masses(&uniform()), &expected)
    }

    #[test]
    fn a_linear_wedge() -> Result<(), AssertionError> {
        let reference = Wedge::parametric_reference();
        let coordinates = prism::<6>(from_fn(|node| reference[node].clone().into()));
        check(
            &masses::<Wedge, 6, 6>(coordinates),
            &coordinates,
            3.0,
            |[x, _, z]| x * z,
            8.0 / 12.0 * 9.0,
        )
    }

    #[test]
    fn a_linear_wedge_matches_the_closed_form() -> Result<(), AssertionError> {
        let reference = Wedge::parametric_reference();
        let element = Wedge::from(ElementNodalReferenceCoordinates::from(prism::<6>(from_fn(
            |node| reference[node].clone().into(),
        ))));
        let mass = DENSITY * Volume::cubic_meters(3.0);
        let expected: ElementNodalMasses<6> = (0..6)
            .map(|a| {
                (0..6)
                    .map(|b| {
                        let triangle = if a % 3 == b % 3 {
                            2.0 / 12.0
                        } else {
                            1.0 / 12.0
                        };
                        let line = if a / 3 == b / 3 { 1.0 / 3.0 } else { 1.0 / 6.0 };
                        mass * (triangle * line)
                    })
                    .collect()
            })
            .collect();
        Assert::default().eq_within_tols(element.nodal_masses(&uniform()), &expected)
    }

    #[test]
    fn a_quadratic_hexahedron() -> Result<(), AssertionError> {
        let coordinates = boxed::<QuadraticHexahedron, 27, 27>();
        check(
            &masses::<QuadraticHexahedron, 27, 27>(coordinates),
            &coordinates,
            6.0,
            |[x, y, z]| x * x * y * y * z * z,
            over_the_box([4, 4, 4]),
        )
    }

    #[test]
    fn a_serendipity_hexahedron() -> Result<(), AssertionError> {
        let coordinates = boxed::<SerendipityHexahedron, 27, 20>();
        check(
            &masses::<SerendipityHexahedron, 27, 20>(coordinates),
            &coordinates,
            6.0,
            |[x, y, z]| x * x * y * z,
            over_the_box([4, 2, 2]),
        )
    }

    #[test]
    fn the_row_sums_of_the_linear_elements_are_their_lumped_masses() -> Result<(), AssertionError> {
        let row_sums = |masses: &ElementNodalMasses<8>| -> ElementNodalLumpedMasses<8> {
            masses
                .iter()
                .map(|row| row.iter().copied().sum::<Quantity<Mass>>())
                .collect()
        };
        let element = Hexahedron::from(hexahedron_coordinates());
        Assert::default().eq_within_tols(
            LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &hexahedron_coordinates()),
            &row_sums(&element.nodal_masses(&uniform())),
        )?;
        let reference = Wedge::parametric_reference();
        let coordinates =
            ElementNodalReferenceCoordinates::<6>::from(prism::<6>(from_fn(|node| {
                reference[node].clone().into()
            })));
        let wedge = Wedge::from(coordinates.clone());
        let wedge_row_sums: ElementNodalLumpedMasses<6> = wedge
            .nodal_masses(&uniform())
            .iter()
            .map(|row| row.iter().copied().sum::<Quantity<Mass>>())
            .collect();
        Assert::default().eq_within_tols(
            LumpedItem::<Density>::nodal_lumped(&wedge, &uniform(), &coordinates),
            &wedge_row_sums,
        )
    }
}

mod lumped {
    use super::*;
    #[test]
    fn shares_a_tetrahedron_equally_with_one_point() -> Result<(), AssertionError> {
        let element = Tetrahedron::<1>::from(tetrahedron_coordinates());
        let expected: ElementNodalLumpedMasses<4> = [DENSITY * element.volume() / 4.0; 4].into();
        Assert::default().eq_within_tols(
            LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &tetrahedron_coordinates()),
            &expected,
        )
    }
    #[test]
    fn shares_a_tetrahedron_equally_with_four_points() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        let expected: ElementNodalLumpedMasses<4> = [DENSITY * element.volume() / 4.0; 4].into();
        Assert::default().eq_within_tols(
            LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &tetrahedron_coordinates()),
            &expected,
        )
    }
    #[test]
    fn shares_a_hexahedron_equally() -> Result<(), AssertionError> {
        let element = Hexahedron::from(hexahedron_coordinates());
        let mass = DENSITY * element.volume();
        Assert::default().eq_within_tols(mass, &(DENSITY * Volume::cubic_meters(6.0)))?;
        let expected: ElementNodalLumpedMasses<8> = [mass / 8.0; 8].into();
        Assert::default().eq_within_tols(
            LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &hexahedron_coordinates()),
            &expected,
        )
    }
    #[test]
    fn is_the_row_sum_of_the_consistent_mass() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        let row_sums: ElementNodalLumpedMasses<4> = element
            .nodal_masses(&varying())
            .iter()
            .map(|row| row.iter().copied().sum::<Quantity<Mass>>())
            .collect();
        Assert::default().eq_within_tols(
            LumpedItem::<Density>::nodal_lumped(&element, &varying(), &tetrahedron_coordinates()),
            &row_sums,
        )
    }
    #[test]
    fn totals_the_mass_integrated_over_the_points() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        let expected = varying()
            .iter()
            .zip(element.integration_weights())
            .map(|(density, integration_weight)| density * integration_weight)
            .sum::<Quantity<Mass>>();
        let total =
            LumpedItem::<Density>::nodal_lumped(&element, &varying(), &tetrahedron_coordinates())
                .iter()
                .copied()
                .sum::<Quantity<Mass>>();
        Assert::default().eq_within_tols(total, &expected)
    }
}

fn pyramid_coordinates() -> ElementNodalReferenceCoordinates<5> {
    ElementNodalReferenceCoordinates::from([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 1.0, 1.5],
    ])
}

mod diagonally_scaled {
    use super::*;
    #[test]
    fn is_the_scaled_diagonal_of_the_consistent_mass() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        let consistent = element.nodal_masses(&varying());
        let total = consistent
            .iter()
            .flat_map(|row| row.iter().copied())
            .sum::<Quantity<Mass>>();
        let trace = (0..4).map(|a| consistent[a][a].value()).sum::<f64>();
        let expected: ElementNodalLumpedMasses<4> = (0..4)
            .map(|a| consistent[a][a] * (total.value() / trace))
            .collect();
        Assert::default().eq_within_tols(
            element.nodal_diagonally_scaled_masses(&varying()),
            &expected,
        )
    }
    #[test]
    fn matches_the_row_sum_on_a_tetrahedron() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        Assert::default().eq_within_tols(
            element.nodal_diagonally_scaled_masses(&uniform()),
            &LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &tetrahedron_coordinates()),
        )
    }
    #[test]
    fn matches_the_row_sum_on_a_hexahedron() -> Result<(), AssertionError> {
        let element = Hexahedron::from(hexahedron_coordinates());
        Assert::default().eq_within_tols(
            element.nodal_diagonally_scaled_masses(&uniform()),
            &LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &hexahedron_coordinates()),
        )
    }
    #[test]
    fn totals_the_mass_integrated_over_the_points() -> Result<(), AssertionError> {
        let element = Tetrahedron::<4>::from(tetrahedron_coordinates());
        let expected = varying()
            .iter()
            .zip(element.integration_weights())
            .map(|(density, integration_weight)| density * integration_weight)
            .sum::<Quantity<Mass>>();
        let total = element
            .nodal_diagonally_scaled_masses(&varying())
            .iter()
            .copied()
            .sum::<Quantity<Mass>>();
        Assert::default().eq_within_tols(total, &expected)
    }
    #[test]
    fn differs_from_the_row_sum_on_a_pyramid_and_keeps_the_mass() -> Result<(), AssertionError> {
        let element = Pyramid::from(pyramid_coordinates());
        let scaled = element.nodal_diagonally_scaled_masses(&uniform());
        let row_sum =
            LumpedItem::<Density>::nodal_lumped(&element, &uniform(), &pyramid_coordinates());
        assert!(scaled.iter().all(|mass| mass.value() > 0.0));
        assert!(
            scaled
                .iter()
                .zip(row_sum.iter())
                .any(|(a, b)| (a.value() - b.value()).abs() > 1e-6 * b.value())
        );
        let total =
            |masses: &ElementNodalLumpedMasses<5>| masses.iter().copied().sum::<Quantity<Mass>>();
        Assert::default().eq_within_tols(total(&scaled), &total(&row_sum))
    }
}
