use super::{Coefficients, potential};
use crate::{
    constitutive::{
        canonical::Canonical,
        fluid::plastic::{Linear, PlasticFlow, RateIndependentPlastic, VonMises},
        solid::{
            elastic_plastic::{ElasticPlastic, ElasticPlasticOrViscoplastic},
            hyperelastic::{Hencky, NeoHookean, SaintVenantKirchhoff},
            hyperelastic_plastic::HyperelasticPlastic,
        },
    },
    math::{
        Quantity,
        assert::{Assert, AssertionError},
        optimize::NewtonRaphson,
    },
    mechanics::DeformationGradient,
    units::Stress,
};

macro_rules! test_incremental {
    ($elastic:ident) => {
        use super::*;
        fn model() -> Canonical<$elastic, PlasticFlow<VonMises, Linear>> {
            Canonical::from((
                $elastic {
                    bulk_modulus: Stress::pascals(13.0),
                    shear_modulus: Stress::pascals(3.0),
                },
                PlasticFlow {
                    surface: VonMises,
                    hardening: Linear {
                        yield_stress: Stress::pascals(2.0),
                        hardening_slope: Stress::pascals(1.0),
                    },
                },
            ))
        }
        fn solver() -> NewtonRaphson {
            NewtonRaphson::default()
        }
        fn stretch() -> DeformationGradient {
            DeformationGradient::from([[1.5, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 0.85]])
        }
        fn general() -> DeformationGradient {
            DeformationGradient::from([[1.5, 0.35, 0.1], [0.0, 0.9, 0.2], [0.0, 0.0, 1.15]])
        }
        #[test]
        fn an_elastic_step_leaves_the_state_and_has_the_elastic_energy()
        -> Result<(), AssertionError> {
            let model = model();
            let state = model.initial_state();
            let f =
                DeformationGradient::from([[1.02, 0.01, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 1.0]]);
            let (energy, stress, updated) = potential(&model, &f, &state, &solver())?;
            let assert = Assert::default();
            assert.eq_within_tols(&updated.0, &state.0)?;
            assert.eq_within_tols(updated.1, &state.1)?;
            assert.eq_within_tols(energy, &model.helmholtz_free_energy_density(&f, &state.0)?)?;
            assert.eq_within_tols(&stress, &model.first_piola_kirchhoff_stress(&f, &state.0)?)
        }
        #[test]
        fn the_stress_is_the_derivative_of_the_potential() -> Result<(), AssertionError> {
            let model = model();
            let mut state = model.initial_state();
            for f in [stretch(), general()] {
                let (_, stress, updated) = potential(&model, &f, &state, &solver())?;
                assert!(updated.1.value() > 0.0, "the step must yield");
                let step = 1e-5;
                for i in 0..3 {
                    for j in 0..3 {
                        let energy = |sign: f64| -> Result<f64, AssertionError> {
                            let mut shifted = f.clone();
                            shifted[i][j] += Quantity::new(sign * step);
                            Ok(potential(&model, &shifted, &state, &solver())?.0.value())
                        };
                        let fd = (energy(1.0)? - energy(-1.0)?) / (2.0 * step);
                        let exact = stress[i][j].value();
                        assert!(
                            (fd - exact).abs() <= 1e-5 * exact.abs().max(1.0),
                            "dW/dF[{i}][{j}]: fd {fd} vs P {exact}",
                        );
                    }
                }
                state = updated;
            }
            Ok(())
        }
        #[test]
        fn the_gradient_is_the_derivative_of_the_objective() -> Result<(), AssertionError> {
            let model = model();
            let state = model.initial_state();
            let c = Coefficients::from([0.05, -0.03, 0.04, 0.02, -0.06]);
            let value = |c: &Coefficients| {
                super::super::evaluate(&model, &general(), &state.0, 0.0, 0.0, c)
            };
            let gradient = value(&c)?.gradient;
            let step = 1e-6;
            for k in 0..5 {
                let shifted = |sign: f64| {
                    let mut shifted = c.clone();
                    shifted[k] += Quantity::new(sign * step);
                    value(&shifted).map(|e| e.energy)
                };
                let fd = (shifted(1.0)? - shifted(-1.0)?) / (2.0 * step);
                let exact = gradient[k].value();
                assert!(
                    (fd - exact).abs() <= 1e-6 * exact.abs().max(1.0),
                    "dg/dc[{k}]: fd {fd} vs {exact}",
                );
            }
            Ok(())
        }
        #[test]
        fn the_coupled_tangent_is_the_symmetric_hessian_of_the_potential()
        -> Result<(), AssertionError> {
            let model = model();
            let state = model.initial_state();
            let f = general();
            let (_, tangent, _) = model.condensed(&f, &state, &solver())?;
            let step = 1e-5;
            for k in 0..3 {
                for l in 0..3 {
                    let stress = |sign: f64| {
                        let mut shifted = f.clone();
                        shifted[k][l] += Quantity::new(sign * step);
                        potential(&model, &shifted, &state, &solver()).map(|p| p.1)
                    };
                    let (plus, minus) = (stress(1.0)?, stress(-1.0)?);
                    for i in 0..3 {
                        for j in 0..3 {
                            let fd = (plus[i][j].value() - minus[i][j].value()) / (2.0 * step);
                            let exact = tangent[i][j][k][l].value();
                            assert!(
                                (fd - exact).abs() <= 1e-4 * exact.abs().max(1.0),
                                "d2W/dF[{i}][{j}][{k}][{l}]: fd {fd} vs tangent {exact}",
                            );
                            let transposed = tangent[k][l][i][j].value();
                            assert!(
                                (transposed - exact).abs() <= 1e-8 * exact.abs().max(1.0),
                                "tangent not symmetric at [{i}][{j}][{k}][{l}]",
                            );
                        }
                    }
                }
            }
            Ok(())
        }
        #[test]
        fn the_hessian_is_the_symmetric_derivative_of_the_gradient() -> Result<(), AssertionError> {
            let model = model();
            let state = model.initial_state();
            let strain_n = 0.02;
            let work_n = 0.0;
            for c in [
                [0.05, -0.03, 0.04, 0.02, -0.06],
                [0.4, 0.3, -0.5, 0.2, 0.1],
                [0.0, 0.3, 0.0, 0.0, 0.0],
            ]
            .map(Coefficients::from)
            {
                let gradient = |c: &Coefficients| {
                    super::super::evaluate(&model, &general(), &state.0, strain_n, work_n, c)
                };
                let evaluation = gradient(&c)?;
                let hessian = super::super::hessian(&model, &general(), strain_n, &c, &evaluation)?;
                let step = 1e-6;
                for l in 0..5 {
                    let shifted = |sign: f64| {
                        let mut shifted = c.clone();
                        shifted[l] += Quantity::new(sign * step);
                        gradient(&shifted).map(|e| e.gradient)
                    };
                    let (plus, minus) = (shifted(1.0)?, shifted(-1.0)?);
                    for k in 0..5 {
                        let fd = (plus[k].value() - minus[k].value()) / (2.0 * step);
                        let exact = hessian[k][l].value();
                        assert!(
                            (fd - exact).abs() <= 1e-6 * exact.abs().max(1.0),
                            "case {c:?} d2g[{k}][{l}]: fd {fd} vs {exact}",
                        );
                        assert!(
                            (exact - hessian[l][k].value()).abs() <= 1e-7 * exact.abs().max(1.0),
                            "case {c:?} hessian not symmetric at [{k}][{l}]",
                        );
                    }
                }
            }
            Ok(())
        }
        #[test]
        fn the_variational_tangent_is_the_symmetric_coupled_tangent() -> Result<(), AssertionError>
        {
            let model = model();
            let second =
                DeformationGradient::from([[1.55, 0.5, 0.1], [0.2, 0.95, 0.3], [-0.1, 0.05, 1.1]]);
            let mut state = model.initial_state();
            for f in [general(), second] {
                let (_, stress, tangent, updated) =
                    super::super::step(&model, &f, &state, &solver())?;
                let (coupled_stress, coupled, _) = model.condensed(&f, &state, &solver())?;
                for i in 0..3 {
                    for j in 0..3 {
                        let exact = coupled_stress[i][j].value();
                        assert!(
                            (stress[i][j].value() - exact).abs() <= 1e-8 * exact.abs().max(1.0),
                            "P[{i}][{j}]: {} vs {exact}",
                            stress[i][j].value(),
                        );
                        for k in 0..3 {
                            for l in 0..3 {
                                let exact = coupled[i][j][k][l].value();
                                let value = tangent[i][j][k][l].value();
                                assert!(
                                    (value - exact).abs() <= 1e-6 * exact.abs().max(1.0),
                                    "C[{i}][{j}][{k}][{l}]: {value} vs coupled {exact}",
                                );
                                let transposed = tangent[k][l][i][j].value();
                                assert!(
                                    (value - transposed).abs() <= 1e-8 * value.abs().max(1.0),
                                    "C not symmetric at [{i}][{j}][{k}][{l}]",
                                );
                            }
                        }
                    }
                }
                assert!(updated.1.value() > 0.0, "the step must yield");
                state = updated;
            }
            Ok(())
        }
        #[test]
        fn the_plastic_deformation_gradient_stays_unimodular() -> Result<(), AssertionError> {
            let model = model();
            let (_, _, updated) = potential(&model, &general(), &model.initial_state(), &solver())?;
            Assert::default().eq_within_tols(updated.0.determinant(), &1.0)
        }
        #[test]
        fn general_steps_are_the_coupled_return_map() -> Result<(), AssertionError> {
            let model = model();
            let second =
                DeformationGradient::from([[1.55, 0.5, 0.1], [0.2, 0.95, 0.3], [-0.1, 0.05, 1.1]]);
            let assert = Assert {
                abs_tol: 1e-8,
                rel_tol: 1e-8,
                ..Default::default()
            };
            let (mut variational, mut coupled) = (model.initial_state(), model.initial_state());
            for f in [general(), second] {
                variational = potential(&model, &f, &variational, &solver())?.2;
                coupled = model.return_map(&f, &coupled)?;
                assert.eq_within_tols(&variational.0, &coupled.0)?;
                assert.eq_within_tols(variational.1, &coupled.1)?;
            }
            assert!(variational.1.value() > 0.0);
            Ok(())
        }
        #[test]
        fn a_coaxial_stretch_is_the_coupled_return_map() -> Result<(), AssertionError> {
            let model = model();
            let state = model.initial_state();
            let (_, _, updated) = potential(&model, &stretch(), &state, &solver())?;
            let coupled = model.return_map(&stretch(), &state)?;
            let assert = Assert {
                abs_tol: 1e-6,
                rel_tol: 1e-6,
                ..Default::default()
            };
            assert.eq_within_tols(&updated.0, &coupled.0)?;
            assert.eq_within_tols(updated.1, &coupled.1)
        }
    };
}

mod neo_hookean {
    test_incremental!(NeoHookean);
}

mod hencky {
    test_incremental!(Hencky);
}

mod saint_venant_kirchhoff {
    test_incremental!(SaintVenantKirchhoff);
}
