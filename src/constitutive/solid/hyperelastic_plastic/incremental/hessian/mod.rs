#[cfg(test)]
mod test;

use super::{Basis, SIZE, basis};
use crate::{
    math::{Intermediate, Rank2, Tensor, TensorError, TensorRank1, TensorRank2, TensorRank3},
    mechanics::{FlowDirectionPlastic, MandelStressElastic, Scalar},
    units::Stress,
};
use core::array::from_fn;

type Table = TensorRank3<3, Intermediate, Intermediate, Intermediate>;

/// The spread of nodes below which the divided difference is summed as a series.
const CLUSTER: Scalar = 0.1;
const TERMS: usize = 10;

/// $`\varphi(x) = (e^x - 1)/x`$, the integral of $`e^{sx}`$ over the unit interval.
fn phi(x: Scalar) -> Scalar {
    if x.abs() < 1e-8 {
        1.0 + 0.5 * x
    } else {
        x.exp_m1() / x
    }
}

/// The second divided difference $`e^{[a,b,c]}`$ of the exponential, which by the
/// Hermite-Genocchi formula is the integral of $`e^{u_0a+u_1b+u_2c}`$ over the unit
/// simplex. It is symmetric in its nodes. For well-separated nodes it is taken from the
/// first divided differences with the largest gap in the denominator; for clustered
/// nodes, where those cancel, it is the series
/// $`e^{m}\sum_n h_n(a-m,b-m,c-m)/(n+2)!`$ about the mean $`m`$, with $`h_n`$ the
/// complete homogeneous symmetric polynomials.
fn divided_difference(a: Scalar, b: Scalar, c: Scalar) -> Scalar {
    let mut nodes = [a, b, c];
    nodes.sort_by(Scalar::total_cmp);
    let [low, middle, high] = nodes;
    if high - low >= CLUSTER {
        let first = |x: Scalar, y: Scalar| x.exp() * phi(y - x);
        (first(low, middle) - first(middle, high)) / (low - high)
    } else {
        let mean = (low + middle + high) / 3.0;
        let offsets = nodes.map(|node| node - mean);
        let mut factorial = 1.0;
        let mut sum = 0.0;
        for n in 0..TERMS {
            factorial *= (n + 2) as Scalar;
            let homogeneous: Scalar = (0..=n)
                .flat_map(|i| (0..=n - i).map(move |j| (i, j)))
                .map(|(i, j)| {
                    offsets[0].powi(i as i32)
                        * offsets[1].powi(j as i32)
                        * offsets[2].powi((n - i - j) as i32)
                })
                .sum();
            sum += homogeneous / factorial;
        }
        mean.exp() * sum
    }
}

/// For the increment $`\mathbf{E}=\sum_k c_k\mathbf{B}_k`$, the tensors
/// ```math
/// \mathbf{Z}_k = \mathrm{D}\exp(\mathbf{E})[\mathbf{B}_k]\exp(-\mathbf{E})
/// = \int_0^1 e^{s\mathbf{E}}\mathbf{B}_k e^{-s\mathbf{E}}\,\mathrm{d}s,
/// ```
/// and the contractions $`T_{kl} = \mathbf{M}:\partial_l\mathbf{Z}_k`$ of the stress with
/// their derivatives along $`\mathbf{B}_l`$. In the eigenbasis of the symmetric
/// $`\mathbf{E}`$ with eigenvalues $`\lambda`$, the first is
/// $`\tilde Z_{ij} = \tilde B_{ij}\,\varphi(\lambda_i-\lambda_j)`$ and the second is
/// ```math
/// \partial_l\tilde Z_{k,ij} = \sum_m \tilde B_{l,im}\tilde B_{k,mj}\,K_1 - \tilde B_{k,im}\tilde B_{l,mj}\,K_2,
/// \qquad K_1 = e^{-\lambda_j}\,e^{[\lambda_j,\lambda_i,\lambda_m]},
/// \quad K_2 = e^{\lambda_i}\,e^{[-\lambda_i,-\lambda_m,-\lambda_j]},
/// ```
/// from the Duhamel formula for the derivative of the matrix exponential, where
/// $`e^{[a,b,c]}`$ is the second divided difference of the exponential.
pub(super) fn right_derivatives(
    increment: &FlowDirectionPlastic,
    mandel_stress: &MandelStressElastic,
) -> Result<(Basis, TensorRank2<SIZE, Intermediate, Intermediate, Stress>), TensorError> {
    let (lambda, rows) = increment.eigen()?;
    let columns = rows.transpose();
    let to_eigenbasis = |x: &FlowDirectionPlastic| &(&rows * x) * &columns;
    let from_eigenbasis = |x: &FlowDirectionPlastic| &(&columns * x) * &rows;
    let bases = basis().iter().map(to_eigenbasis).collect::<Basis>();
    let stress = &(&rows * mandel_stress) * &columns;
    let first = Table::from(from_fn(|i| {
        from_fn(|j| {
            from_fn(|m| (-lambda[j]).exp() * divided_difference(lambda[j], lambda[i], lambda[m]))
        })
    }));
    let second = Table::from(from_fn(|i| {
        from_fn(|j| {
            from_fn(|m| lambda[i].exp() * divided_difference(-lambda[i], -lambda[m], -lambda[j]))
        })
    }));
    let z = bases
        .iter()
        .map(|base| {
            from_eigenbasis(&FlowDirectionPlastic::from(from_fn(|i| {
                from_fn(|j| base[i][j].value() * phi(lambda[i] - lambda[j]))
            })))
        })
        .collect();
    let t = (0..SIZE)
        .map(|k| {
            (0..SIZE)
                .map(|l| {
                    (0..3)
                        .flat_map(|i| (0..3).map(move |j| (i, j)))
                        .map(|(i, j)| {
                            stress[i][j].value()
                                * (0..3)
                                    .map(|m| {
                                        bases[l][i][m].value()
                                            * bases[k][m][j].value()
                                            * first[i][j][m].value()
                                            - bases[k][i][m].value()
                                                * bases[l][m][j].value()
                                                * second[i][j][m].value()
                                    })
                                    .sum::<Scalar>()
                        })
                        .sum::<Scalar>()
                })
                .collect::<TensorRank1<SIZE, Intermediate, Stress>>()
        })
        .collect();
    Ok((z, t))
}
