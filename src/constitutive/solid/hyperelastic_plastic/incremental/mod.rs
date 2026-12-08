#[cfg(test)]
mod test;

mod hessian;

use self::hessian::right_derivatives;
use super::HyperelasticPlastic;
use crate::{
    constitutive::{
        ConstitutiveError,
        fluid::plastic::{PlasticStateVariables, PlasticWork},
        solid::elastic_plastic::coupled::Linearization,
    },
    math::{
        ContractThirdFourthWithFirstSecond, ContractWith, Current, Intermediate, Quantity, Rank2,
        Reference, SquareMatrix, Tensor, TensorArray, TensorRank1, TensorRank2, TensorRank2List,
        Vector,
        optimize::{NewtonRaphson, converged, limit_decrement},
    },
    mechanics::{
        DeformationGradient, DeformationGradientPlastic, FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness, FlowDirectionPlastic, MandelStressElastic, Scalar,
    },
    units::{EnergyDensity, Stress},
};

const SIZE: usize = 5;
const INITIAL_INCREMENT: Scalar = 1e-3;
const SUFFICIENT_DECREASE: Scalar = 1e-4;
const MINIMUM_STEP: Scalar = 1e-10;
const ROUNDOFF: Scalar = 1e-14;
/// How far past the yield surface, relative to the yield stress, a state must be to be
/// plastic. The state a load step starts from lies on the surface to round-off, and the
/// minimizer there is the kink at the zero increment, which Newton only approaches by
/// halving the increment each step.
const ELASTIC_TOLERANCE: Scalar = 1e-12;
/// The least fraction of the increment's size a step may leave. The potential is
/// nonsmooth at the zero increment, so a step must not collapse onto or through it.
const SHRINK: Scalar = 0.1;

/// The coordinates of a plastic increment in the orthonormal [`basis`] of the symmetric,
/// trace-free tensors.
type Coefficients = TensorRank1<SIZE, Intermediate>;
type Basis = TensorRank2List<3, Intermediate, Intermediate, SIZE>;
type Hessian = TensorRank2<SIZE, Intermediate, Intermediate>;

pub(crate) struct Converged {
    c: Coefficients,
    evaluation: Evaluation,
    strain: Scalar,
}

struct Evaluation {
    plastic: DeformationGradientPlastic,
    deviatoric: MandelStressElastic,
    energy: Scalar,
    gradient: Coefficients,
}

fn basis() -> Basis {
    let (a, b, c) = (
        1.0 / 2.0_f64.sqrt(),
        1.0 / 6.0_f64.sqrt(),
        2.0 / 6.0_f64.sqrt(),
    );
    Basis::from([
        [[a, 0.0, 0.0], [0.0, -a, 0.0], [0.0, 0.0, 0.0]],
        [[b, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, -c]],
        [[0.0, a, 0.0], [a, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, a], [0.0, 0.0, 0.0], [a, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, a], [0.0, a, 0.0]],
    ])
}

fn increment(c: &Coefficients) -> FlowDirectionPlastic {
    basis()
        .iter()
        .zip(c.iter())
        .map(|(direction, c)| direction * c.value())
        .sum()
}

fn vector(c: &Coefficients) -> Vector {
    c.iter().map(|c| c.value()).collect()
}

fn square_matrix(hessian: &Hessian) -> SquareMatrix {
    hessian.iter().map(vector).collect()
}

/// The incremental potential of the plastic increment $`\mathbf{E}`$ at fixed $`\mathbf{F}`$,
/// ```math
/// g(\mathbf{E}) = a\big(\mathbf{F},\exp(\mathbf{E})\mathbf{F}_\mathrm{p}^n\big)
/// + w_\mathrm{p}\big(\varepsilon_\mathrm{p}^n + |\mathbf{E}|\big) - w_\mathrm{p}(\varepsilon_\mathrm{p}^n),
/// ```
/// and its gradient with respect to the coefficients of $`\mathbf{E}`$ in an orthonormal
/// basis of the symmetric, trace-free tensors,
/// ```math
/// \frac{\partial g}{\partial c_k} = -\mathbf{M}_\mathrm{e}':\Big(\mathrm{D}\exp(\mathbf{E})[\mathbf{B}_k]\exp(-\mathbf{E})\Big)
/// + Y(\varepsilon_\mathrm{p}^n + |\mathbf{E}|)\,\frac{c_k}{|\mathbf{c}|}.
/// ```
fn evaluate<C: HyperelasticPlastic + PlasticWork>(
    model: &C,
    f: &DeformationGradient,
    f_p_n: &DeformationGradientPlastic,
    strain_n: Scalar,
    work_n: Scalar,
    c: &Coefficients,
) -> Result<Evaluation, ConstitutiveError> {
    let e = increment(c);
    let plastic = e.expm()? * f_p_n;
    let norm = c.norm().value();
    let strain = Quantity::new(strain_n + norm);
    let energy = model.helmholtz_free_energy_density(f, &plastic)?.value()
        + model.plastic_work_density(strain)?.value()
        - work_n;
    let deviatoric: MandelStressElastic = model.mandel_stress(f, &plastic)?.deviatoric();
    let yield_stress = model.yield_stress(strain)?.value();
    let exponential_derivative = e.dexpm()?;
    let inverse = (&e * -1.0).expm()?;
    let gradient = basis()
        .iter()
        .zip(c.iter())
        .map(|(direction, c)| {
            let rate = (&exponential_derivative).contract_third_fourth_with_first_second(direction)
                * &inverse;
            let flow = if norm > 0.0 {
                yield_stress * c.value() / norm
            } else {
                0.0
            };
            flow - (deviatoric.transpose() * rate).trace().value()
        })
        .collect();
    Ok(Evaluation {
        plastic,
        deviatoric,
        energy,
        gradient,
    })
}

/// The Hessian of the incremental potential with respect to the coefficients,
/// ```math
/// \frac{\partial^2 g}{\partial c_k\,\partial c_l}
/// = -\partial_l\mathbf{M}_\mathrm{e}':\mathbf{Z}_k - \mathbf{M}_\mathrm{e}':\partial_l\mathbf{Z}_k
/// + \frac{H\,c_kc_l}{|\mathbf{c}|^2} + \frac{Y}{|\mathbf{c}|}\Big(\delta_{kl} - \frac{c_kc_l}{|\mathbf{c}|^2}\Big),
/// ```
/// where $`H`$ is the hardening modulus, $`\mathbf{Z}_k = \mathrm{D}\exp(\mathbf{E})[\mathbf{B}_k]\exp(-\mathbf{E})`$
/// so that $`\partial_l\mathbf{F}_\mathrm{p} = \mathbf{Z}_l\mathbf{F}_\mathrm{p}`$, and the derivative
/// of the Mandel stress is the linearization of the elastic response along that change.
fn hessian<C: HyperelasticPlastic + PlasticWork>(
    model: &C,
    f: &DeformationGradient,
    strain_n: Scalar,
    c: &Coefficients,
    evaluation: &Evaluation,
) -> Result<Hessian, ConstitutiveError> {
    let (z, t) = right_derivatives(&increment(c), &evaluation.deviatoric)?;
    let linearization = Linearization::new(model, f, &evaluation.plastic)?;
    let rates = z
        .iter()
        .map(|z| {
            linearization
                .mandel_derivative(&DeformationGradient::zero(), &(z * &evaluation.plastic))
        })
        .collect::<TensorRank2List<3, Intermediate, Intermediate, SIZE, Stress>>();
    let norm = c.norm().value();
    let strain = Quantity::new(strain_n + norm);
    let yield_stress = model.yield_stress(strain)?.value();
    let modulus = model.hardening_modulus(strain)?.value();
    Ok((0..SIZE)
        .map(|k| {
            (0..SIZE)
                .map(|l| {
                    let coupling = rates[l].contract_with(&z[k]).value();
                    let radial = c[k].value() * c[l].value() / (norm * norm);
                    let identity = if k == l { 1.0 } else { 0.0 };
                    -coupling - t[k][l].value()
                        + modulus * radial
                        + yield_stress * (identity - radial) / norm
                })
                .collect::<TensorRank1<SIZE, Intermediate>>()
        })
        .collect())
}

/// The local solve of the incremental potential: the plastic increment minimizing
/// $`g(\mathbf{E})`$ at fixed $`\mathbf{F}`$. Returns `None` for an elastic step, whose
/// trial state does not violate the yield condition and so has $`\mathbf{E}=\mathbf{0}`$.
///
/// A damped Newton iteration on the gradient with a backtracking line search on $`g`$,
/// with the analytic Hessian.
pub(crate) fn solve<C: HyperelasticPlastic + PlasticWork>(
    model: &C,
    f: &DeformationGradient,
    state: &PlasticStateVariables,
    local_solver: &NewtonRaphson,
) -> Result<Option<Converged>, ConstitutiveError> {
    let (f_p_n, &strain_n): (&DeformationGradientPlastic, &Quantity) = state.into();
    let strain_n = strain_n.value();
    let deviatoric: MandelStressElastic = model.mandel_stress(f, f_p_n)?.deviatoric();
    let yield_stress = model.yield_stress(Quantity::new(strain_n))?.value();
    if model
        .yield_function(&deviatoric, Quantity::new(strain_n))?
        .value()
        <= ELASTIC_TOLERANCE * yield_stress.abs().max(1.0)
    {
        return Ok(None);
    }
    let work_n = model.plastic_work_density(Quantity::new(strain_n))?.value();
    let conjugate: Coefficients = basis()
        .iter()
        .map(|direction| (deviatoric.transpose() * direction).trace().value())
        .collect();
    let mut c = &conjugate * (INITIAL_INCREMENT / conjugate.norm().value());
    let mut evaluation = evaluate(model, f, f_p_n, strain_n, work_n, &c)?;
    let mut scales = None;
    let mut steps = 0;
    loop {
        let residual = vector(&evaluation.gradient);
        if converged(local_solver, &residual, SIZE, &mut scales) {
            return Ok(Some(Converged {
                strain: strain_n + c.norm().value(),
                c,
                evaluation,
            }));
        } else if steps == local_solver.max_steps {
            return Err(ConstitutiveError::ReturnMapDidNotConverge(
                local_solver.max_steps,
            ));
        }
        steps += 1;
        let mut decrement =
            square_matrix(&hessian(model, f, strain_n, &c, &evaluation)?).solve_lu(&residual)?;
        let mut slope = evaluation
            .gradient
            .full_contraction(&Coefficients::from(decrement.clone()));
        if slope <= 0.0 {
            decrement = residual.clone();
            slope = evaluation.gradient.full_contraction(&evaluation.gradient);
        }
        limit_decrement(local_solver, &mut [(&mut decrement, SIZE)]);
        let decrement = Coefficients::from(decrement);
        let mut step = 1.0;
        let trial = loop {
            let trial = &c - &decrement * step;
            if trial.norm().value() < SHRINK * c.norm().value() && step >= MINIMUM_STEP {
                step *= 0.5;
                continue;
            }
            let candidate = evaluate(model, f, f_p_n, strain_n, work_n, &trial)?;
            let roundoff = ROUNDOFF * evaluation.energy.abs().max(1.0);
            if candidate.energy <= evaluation.energy - SUFFICIENT_DECREASE * step * slope + roundoff
                || step < MINIMUM_STEP
            {
                break (trial, candidate);
            }
            step *= 0.5;
        };
        (c, evaluation) = trial;
    }
}

/// The incremental potential, the first Piola-Kirchhoff stress and the updated plastic
/// state of one load step.
///
/// The stress is the derivative of the potential with respect to the deformation
/// gradient. Because the local solve is a stationary point, it is the elastic stress at
/// the converged plastic state, with no contribution from the plastic increment.
pub(crate) fn potential<C: HyperelasticPlastic + PlasticWork>(
    model: &C,
    f: &DeformationGradient,
    state: &PlasticStateVariables,
    local_solver: &NewtonRaphson,
) -> Result<
    (
        Quantity<EnergyDensity>,
        FirstPiolaKirchhoffStress,
        PlasticStateVariables,
    ),
    ConstitutiveError,
> {
    let (f_p_n, _): (&DeformationGradientPlastic, &Quantity) = state.into();
    match solve(model, f, state, local_solver)? {
        None => Ok((
            model.helmholtz_free_energy_density(f, f_p_n)?,
            model.first_piola_kirchhoff_stress(f, f_p_n)?,
            state.clone(),
        )),
        Some(Converged {
            evaluation, strain, ..
        }) => Ok((
            Quantity::new(evaluation.energy),
            model.first_piola_kirchhoff_stress(f, &evaluation.plastic)?,
            (evaluation.plastic, Quantity::new(strain)).into(),
        )),
    }
}

/// The incremental potential, the stress, the tangent stiffness and the updated plastic
/// state of one load step.
///
/// The tangent is the derivative of the stress with the plastic increment following the
/// deformation gradient, by the implicit function theorem on the stationarity of the
/// local solve,
/// ```math
/// \mathcal{C} = \mathcal{C}_\mathrm{e} - \sum_{k,l}\mathbf{S}_k\otimes\mathbf{S}_l\,(H^{-1})_{kl},
/// \qquad \mathbf{S}_k = \frac{\partial\mathbf{P}}{\partial c_k},
/// ```
/// where $`H`$ is the Hessian of the local problem and $`\mathcal{C}_\mathrm{e}`$ the tangent
/// at the converged plastic state. The mixed second derivative of the potential equals
/// $`\mathbf{S}_k`$ in both orders, so the result is symmetric by construction.
pub(crate) fn step<C: HyperelasticPlastic + PlasticWork>(
    model: &C,
    f: &DeformationGradient,
    state: &PlasticStateVariables,
    local_solver: &NewtonRaphson,
) -> Result<
    (
        Quantity<EnergyDensity>,
        FirstPiolaKirchhoffStress,
        FirstPiolaKirchhoffTangentStiffness,
        PlasticStateVariables,
    ),
    ConstitutiveError,
> {
    let (f_p_n, &strain_n): (&DeformationGradientPlastic, &Quantity) = state.into();
    let Some(Converged {
        c,
        evaluation,
        strain,
    }) = solve(model, f, state, local_solver)?
    else {
        return Ok((
            model.helmholtz_free_energy_density(f, f_p_n)?,
            model.first_piola_kirchhoff_stress(f, f_p_n)?,
            model.first_piola_kirchhoff_tangent_stiffness(f, f_p_n)?,
            state.clone(),
        ));
    };
    let (z, _) = right_derivatives(&increment(&c), &evaluation.deviatoric)?;
    let linearization = Linearization::new(model, f, &evaluation.plastic)?;
    let rates = z
        .iter()
        .map(|z| {
            linearization
                .stress_derivative(&DeformationGradient::zero(), &(z * &evaluation.plastic))
        })
        .collect::<TensorRank2List<3, Current, Reference, SIZE, Stress>>();
    let lu =
        square_matrix(&hessian(model, f, strain_n.value(), &c, &evaluation)?).factorize_lu()?;
    let solved: Vec<Vector> = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| {
            lu.solve(
                &(0..SIZE)
                    .map(|k| rates[k][i][j].value())
                    .collect::<Vec<_>>()
                    .into(),
            )
        })
        .collect();
    let mut tangent = linearization.tangent.clone();
    for i in 0..3 {
        for j in 0..3 {
            for m in 0..3 {
                for n in 0..3 {
                    tangent[i][j][m][n] -= Quantity::new(
                        (0..SIZE)
                            .map(|k| rates[k][i][j].value() * solved[3 * m + n][k])
                            .sum::<Scalar>(),
                    )
                }
            }
        }
    }
    Ok((
        Quantity::new(evaluation.energy),
        model.first_piola_kirchhoff_stress(f, &evaluation.plastic)?,
        tangent,
        (evaluation.plastic, Quantity::new(strain)).into(),
    ))
}
