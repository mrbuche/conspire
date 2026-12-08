//! Hyperelastic-plastic solid constitutive models.

mod canonical;
mod incremental;

use crate::{
    constitutive::{
        ConstitutiveError,
        fluid::plastic::{PlasticStateVariablesHistory, PlasticWork, Variational},
        solid::elastic_plastic::{AppliedLoad, ElasticPlastic, bcs},
    },
    math::{
        Quantity, TensorArray, Vector,
        optimize::{EqualityConstraint, NewtonRaphson, Optimization},
    },
    mechanics::{
        DeformationGradient, DeformationGradientPlastic, DeformationGradients,
        FirstPiolaKirchhoffStress, FirstPiolaKirchhoffTangentStiffness, Times,
    },
    units::EnergyDensity,
};

/// Required methods for hyperelastic-plastic solid constitutive models.
pub trait HyperelasticPlastic
where
    Self: ElasticPlastic,
{
    /// Calculates and returns the Helmholtz free energy density.
    ///
    /// ```math
    /// a = a(\mathbf{F}_\mathrm{e})
    /// ```
    fn helmholtz_free_energy_density(
        &self,
        deformation_gradient: &DeformationGradient,
        deformation_gradient_p: &DeformationGradientPlastic,
    ) -> Result<Quantity<EnergyDensity>, ConstitutiveError>;
}

/// Minimization methods for hyperelastic-plastic solid constitutive models.
pub trait Minimize {
    /// Solve for the unknown components of the deformation gradients under an applied load.
    ///
    /// ```math
    /// \Pi(\mathbf{F},\boldsymbol{\lambda}) = W(\mathbf{F};\mathbf{F}_\mathrm{p}^n,\varepsilon_\mathrm{p}^n) - \boldsymbol{\lambda}:(\mathbf{F} - \mathbf{F}_0) - \mathbf{P}_0:\mathbf{F}
    /// ```
    /// where the incremental potential $`W`$ is the minimum over the plastic increment
    /// $`\mathbf{E}`$ of
    /// ```math
    /// a\big(\mathbf{F},\exp(\mathbf{E})\mathbf{F}_\mathrm{p}^n\big)
    /// + w_\mathrm{p}\big(\varepsilon_\mathrm{p}^n + |\mathbf{E}|\big) - w_\mathrm{p}(\varepsilon_\mathrm{p}^n).
    /// ```
    /// The plastic state is committed after each load step. The Hessian of the potential,
    /// the tangent stiffness of the condensed local problem, is symmetric.
    fn minimize(
        &self,
        applied_load: AppliedLoad,
        solver: impl Optimization<
            Quantity<EnergyDensity>,
            FirstPiolaKirchhoffStress,
            FirstPiolaKirchhoffTangentStiffness,
            DeformationGradient,
        >,
    ) -> Result<(Times, DeformationGradients, PlasticStateVariablesHistory), ConstitutiveError>;
}

impl<C> Minimize for C
where
    C: HyperelasticPlastic + PlasticWork + Variational,
{
    fn minimize(
        &self,
        applied_load: AppliedLoad,
        solver: impl Optimization<
            Quantity<EnergyDensity>,
            FirstPiolaKirchhoffStress,
            FirstPiolaKirchhoffTangentStiffness,
            DeformationGradient,
        >,
    ) -> Result<(Times, DeformationGradients, PlasticStateVariablesHistory), ConstitutiveError>
    {
        let (matrix, prescribed, time) = bcs(applied_load);
        let mut vector = Vector::zero(matrix.len());
        let local_solver = NewtonRaphson::default();
        let mut state = self.initial_state();
        let mut deformation_gradient = DeformationGradient::identity();
        let mut deformation_gradients = vec![deformation_gradient.clone()];
        let mut states = vec![state.clone()];
        for time_step in time.iter().skip(1) {
            prescribed
                .iter()
                .for_each(|(index, function)| vector[*index] = function(*time_step));
            let previous_state = state.clone();
            deformation_gradient = solver
                .minimize(
                    |deformation_gradient: &DeformationGradient| {
                        incremental::potential(
                            self,
                            deformation_gradient,
                            &previous_state,
                            &local_solver,
                        )
                        .map(|(energy, _, _)| energy)
                        .map_err(|error| error.to_string())
                    },
                    |deformation_gradient: &DeformationGradient| {
                        incremental::potential(
                            self,
                            deformation_gradient,
                            &previous_state,
                            &local_solver,
                        )
                        .map(|(_, stress, _)| stress)
                        .map_err(|error| error.to_string())
                    },
                    |deformation_gradient: &DeformationGradient| {
                        incremental::step(
                            self,
                            deformation_gradient,
                            &previous_state,
                            &local_solver,
                        )
                        .map(|(_, _, tangent, _)| tangent)
                        .map_err(|error| error.to_string())
                    },
                    deformation_gradient.clone(),
                    vec![EqualityConstraint::Linear(matrix.clone(), vector.clone())],
                    None,
                )
                .map_err(ConstitutiveError::from)?;
            state = incremental::potential(
                self,
                &deformation_gradient,
                &previous_state,
                &local_solver,
            )?
            .2;
            deformation_gradients.push(deformation_gradient.clone());
            states.push(state.clone());
        }
        Ok((
            time.iter().copied().collect(),
            deformation_gradients.into(),
            states.into(),
        ))
    }
}
