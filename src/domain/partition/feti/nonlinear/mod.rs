use super::{
    block::{
        element::{LocalElements, positions},
        solve::SolveError,
    },
    dual_primal::{
        BoundaryConditions, CornerDofs, CornerSelection, DualPrimalSplit, build_splits,
        coarse::{Coarse, CoarseSystem},
        condense::Condensed,
    },
    interface::{Interface, build_interfaces},
    pcg::{Preconditioner, primal_recovery, projected_pcg_with},
    subdomain::{DirichletLocal, Subdomain},
};
use crate::{
    domain::NodalCoordinates,
    geometry::mesh::Partition,
    math::{
        Scalar, SquareMatrix, Tensor, Vector,
        optimize::{KrylovMethod, TrustRegion},
    },
};
use std::collections::HashMap;

/// Nonlinear FETI-DP, with the subdomains and the corner problem eliminated
/// nonlinearly.
///
/// For multipliers `lambda` on the interface, every subdomain is solved by
/// Newton's method for its own state, the corners tied together, and what is
/// left is that the copies of an interface node disagree by the jump
/// `B x(lambda)`. Newton's method on `lambda` drives the jump to zero, its
/// tangent being the dual operator of FETI-DP at the states that were reached.
///
/// Only pinned degrees of freedom are supported, each held at the value it
/// has in the initial guess.
pub struct NonlinearFeti {
    pub partition: Partition,
    pub preconditioner: Preconditioner,
    pub method: KrylovMethod,
    pub rel_tol: Scalar,
    pub inner_tolerance: Scalar,
    pub inner_max_steps: usize,
    pub outer_tolerance: Scalar,
    pub outer_max_steps: usize,
    /// How far a step of the subdomains is trusted, in coordinates.
    pub trust_region: TrustRegion,
}

impl Default for NonlinearFeti {
    fn default() -> Self {
        Self {
            partition: Partition::default(),
            preconditioner: Preconditioner::Dirichlet,
            method: KrylovMethod::ConjugateGradients,
            rel_tol: 1e-8,
            inner_tolerance: 1e-9,
            inner_max_steps: 25,
            outer_tolerance: 1e-9,
            outer_max_steps: 25,
            trust_region: TrustRegion::None,
        }
    }
}

/// What a nonlinear FETI-DP solve did.
#[derive(Clone, Debug, Default)]
pub struct NonlinearReport {
    /// The number of Newton steps on the multipliers.
    pub outer_steps: usize,
    /// The number of Newton steps on the subdomains, for each solve of them.
    pub inner_steps: Vec<usize>,
    /// The largest jump across the interface when it stopped.
    pub jump: Scalar,
}

const ARMIJO: Scalar = 1e-4;
const MINIMUM_STEP: Scalar = 1e-3;

struct Layout<'a> {
    partition: &'a Partition,
    nodes: &'a [Vec<usize>],
    local: Vec<HashMap<usize, usize>>,
    element_nodes: Vec<Vec<usize>>,
    interfaces: Vec<Interface>,
    num_multipliers: usize,
    splits: Vec<DualPrimalSplit>,
    corner_dofs: CornerDofs,
}

struct Linearized {
    subdomains: Vec<Subdomain<()>>,
    coarse: Coarse,
    reduced_force: Vector,
}

impl NonlinearFeti {
    /// Solves a block for its nodal coordinates.
    pub fn solve<B>(
        &self,
        block: &B,
        initial_guess: &NodalCoordinates<3>,
        boundary_conditions: &BoundaryConditions,
    ) -> Result<NodalCoordinates<3>, SolveError>
    where
        B: LocalElements,
    {
        self.solve_reported(block, initial_guess, boundary_conditions)
            .map(|(coordinates, _)| coordinates)
    }
    /// Solves a block for its nodal coordinates, saying how it went.
    pub fn solve_reported<B>(
        &self,
        block: &B,
        initial_guess: &NodalCoordinates<3>,
        boundary_conditions: &BoundaryConditions,
    ) -> Result<(NodalCoordinates<3>, NonlinearReport), SolveError>
    where
        B: LocalElements,
    {
        let initial = positions(initial_guess);
        let layout = self.layout(block, initial.len(), boundary_conditions)?;
        let mut states: Vec<Vec<[f64; 3]>> = layout
            .nodes
            .iter()
            .map(|nodes| nodes.iter().map(|&node| initial[node]).collect())
            .collect();
        let mut lambda = Vector::zero(layout.num_multipliers);
        let mut report = NonlinearReport::default();
        report
            .inner_steps
            .push(self.converge_subdomains(block, &layout, &mut states, &lambda)?);
        loop {
            let jump = self.jump(&layout, &states);
            report.jump = jump.iter().fold(0.0_f64, |m, &entry| m.max(entry.abs()));
            if report.jump <= self.outer_tolerance {
                break;
            }
            if report.outer_steps == self.outer_max_steps {
                return Err(SolveError::NotConverged(format!(
                    "The jump across the interface is {:e} after {} steps.",
                    report.jump, report.outer_steps
                )));
            }
            let (stiffnesses, forces) = self.systems(block, &layout, &states, &lambda)?;
            let linearized = self.linearize(&layout, &stiffnesses, &forces)?;
            let correction = projected_pcg_with(
                &linearized.subdomains,
                &linearized.coarse,
                &jump,
                self.preconditioner,
                self.rel_tol,
                self.method,
            )?;
            let saved = states.clone();
            let mut size = 1.0;
            loop {
                let mut trial = lambda.clone();
                (0..trial.len()).for_each(|i| trial[i] += size * correction[i]);
                states.clone_from(&saved);
                match self.converge_subdomains(block, &layout, &mut states, &trial) {
                    Ok(steps) => {
                        report.inner_steps.push(steps);
                        lambda = trial;
                        break;
                    }
                    Err(SolveError::Element(_) | SolveError::NotConverged(_))
                        if size > MINIMUM_STEP =>
                    {
                        size *= 0.5
                    }
                    Err(error) => return Err(error),
                }
            }
            report.outer_steps += 1;
        }
        let mut coordinates = initial;
        layout
            .nodes
            .iter()
            .zip(&states)
            .rev()
            .for_each(|(nodes, state)| {
                nodes
                    .iter()
                    .zip(state)
                    .for_each(|(&node, &value)| coordinates[node] = value)
            });
        Ok((NodalCoordinates::from(coordinates), report))
    }
    fn layout<'a, B>(
        &'a self,
        block: &B,
        number_of_nodes: usize,
        boundary_conditions: &BoundaryConditions,
    ) -> Result<Layout<'a>, SolveError>
    where
        B: LocalElements,
    {
        if self.partition.elements_parts().len() != block.number_of_elements() {
            return Err(SolveError::Partition(
                "The partition must assign every element to a subdomain.".to_string(),
            ));
        }
        let corners = CornerSelection::from_partition(&self.partition);
        let (interfaces, num_multipliers) = build_interfaces(&self.partition, &corners, 3);
        let (splits, corner_dofs) = build_splits(&self.partition, &corners, boundary_conditions, 3);
        let nodes = self.partition.parts_nodes();
        debug_assert!(nodes.iter().flatten().all(|&node| node < number_of_nodes));
        Ok(Layout {
            partition: &self.partition,
            nodes,
            local: nodes
                .iter()
                .map(|nodes| {
                    nodes
                        .iter()
                        .enumerate()
                        .map(|(local, &node)| (node, local))
                        .collect()
                })
                .collect(),
            element_nodes: (0..block.number_of_elements())
                .map(|element| block.element_nodes(element))
                .collect(),
            interfaces,
            num_multipliers,
            splits,
            corner_dofs,
        })
    }
    /// The force and stiffness of every subdomain at its own state, with the
    /// force of the multipliers on it.
    fn systems<B>(
        &self,
        block: &B,
        layout: &Layout,
        states: &[Vec<[f64; 3]>],
        lambda: &Vector,
    ) -> Result<(Vec<SquareMatrix>, Vec<Vector>), SolveError>
    where
        B: LocalElements,
    {
        let mut stiffnesses = Vec::with_capacity(states.len());
        let mut forces = Vec::with_capacity(states.len());
        for (part, state) in states.iter().enumerate() {
            let size = 3 * state.len();
            let mut stiffness = SquareMatrix::zero(size);
            let mut force = Vector::zero(size);
            for &element in layout.partition.part_elements(part) {
                let locals: Vec<usize> = layout.element_nodes[element]
                    .iter()
                    .map(|node| layout.local[part][node])
                    .collect();
                let coordinates: Vec<[f64; 3]> = locals.iter().map(|&local| state[local]).collect();
                let system = block.element_system_at(element, &coordinates)?;
                let dofs: Vec<usize> = locals
                    .iter()
                    .flat_map(|&local| (0..3).map(move |i| 3 * local + i))
                    .collect();
                dofs.iter().enumerate().for_each(|(a, &dof_a)| {
                    force[dof_a] += system.force[a];
                    dofs.iter()
                        .enumerate()
                        .for_each(|(b, &dof_b)| stiffness[dof_a][dof_b] += system.stiffness[a][b])
                })
            }
            let multipliers = layout.interfaces[part].apply_transpose(lambda, size);
            (0..size).for_each(|dof| force[dof] += multipliers[dof]);
            stiffnesses.push(stiffness);
            forces.push(force);
        }
        Ok((stiffnesses, forces))
    }
    /// The condensed systems of the subdomains and the corner problem.
    fn linearize(
        &self,
        layout: &Layout,
        stiffnesses: &[SquareMatrix],
        forces: &[Vector],
    ) -> Result<Linearized, SolveError> {
        let condensed = (0..stiffnesses.len())
            .map(|part| {
                Condensed::try_condense(
                    &stiffnesses[part],
                    &forces[part],
                    layout.splits[part].primal(),
                    layout.splits[part].dual(),
                )
                .ok_or(SolveError::SingularSubdomain(part))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (schur, reduced_force) =
            CoarseSystem::assemble(&condensed, &layout.splits, &layout.corner_dofs);
        let coarse = Coarse::try_from(schur).map_err(|_| SolveError::SingularCoarseProblem)?;
        let subdomains = (0..stiffnesses.len())
            .map(|part| {
                let dual_dofs = layout.splits[part].dual().to_vec();
                let dual_stiffness: SquareMatrix = dual_dofs
                    .iter()
                    .map(|&row| {
                        dual_dofs
                            .iter()
                            .map(|&col| stiffnesses[part][row][col])
                            .collect()
                    })
                    .collect();
                let dual_factor = dual_stiffness
                    .factorize_lu()
                    .map_err(|_| SolveError::SingularSubdomain(part))?;
                let dirichlet = DirichletLocal::try_build(
                    &stiffnesses[part],
                    &dual_dofs,
                    layout.interfaces[part].dofs(),
                )
                .ok_or(SolveError::SingularInterior(part))?;
                Ok(Subdomain::new(
                    (),
                    layout.interfaces[part].clone(),
                    dual_stiffness,
                    dual_factor,
                    dual_dofs,
                    3 * layout.nodes[part].len(),
                    condensed[part].dual_map.clone(),
                    condensed[part].primal_map.clone(),
                    layout.splits[part].primal().to_vec(),
                    layout.splits[part].primal_global().to_vec(),
                    dirichlet,
                ))
            })
            .collect::<Result<Vec<_>, SolveError>>()?;
        Ok(Linearized {
            subdomains,
            coarse,
            reduced_force,
        })
    }
    /// Newton's method on every subdomain, the corners tied together, at
    /// fixed multipliers, saying how many steps it took.
    fn converge_subdomains<B>(
        &self,
        block: &B,
        layout: &Layout,
        states: &mut [Vec<[f64; 3]>],
        lambda: &Vector,
    ) -> Result<usize, SolveError>
    where
        B: LocalElements,
    {
        for step in 0..=self.inner_max_steps {
            let (stiffnesses, forces) = self.systems(block, layout, states, lambda)?;
            let residual = self.residual(layout, &forces);
            if residual <= self.inner_tolerance {
                return Ok(step);
            }
            if step == self.inner_max_steps {
                return Err(SolveError::NotConverged(format!(
                    "The subdomains are at {:e} after {} steps.",
                    residual, step
                )));
            }
            let linearized = self.linearize(layout, &stiffnesses, &forces)?;
            let corner_solution = linearized.coarse.solve(&linearized.reduced_force);
            let mut decrements = primal_recovery(
                &linearized.subdomains,
                &forces,
                &corner_solution,
                &Vector::zero(layout.num_multipliers),
            );
            self.trust_region.limit(
                &mut decrements
                    .iter_mut()
                    .map(|decrement| {
                        let size = decrement.len();
                        (decrement, size)
                    })
                    .collect::<Vec<_>>(),
            );
            let mut size = 1.0;
            loop {
                let trial: Vec<Vec<[f64; 3]>> = states
                    .iter()
                    .zip(&decrements)
                    .map(|(state, decrement)| {
                        state
                            .iter()
                            .enumerate()
                            .map(|(local, value)| {
                                std::array::from_fn(|i| value[i] - size * decrement[3 * local + i])
                            })
                            .collect()
                    })
                    .collect();
                match self.systems(block, layout, &trial, lambda) {
                    Ok((_, trial_forces))
                        if self.residual(layout, &trial_forces)
                            <= (1.0 - ARMIJO * size) * residual
                            || size <= MINIMUM_STEP =>
                    {
                        states
                            .iter_mut()
                            .zip(trial)
                            .for_each(|(state, trial)| *state = trial);
                        break;
                    }
                    Ok(_) => size *= 0.5,
                    Err(SolveError::Element(_)) if size > MINIMUM_STEP => size *= 0.5,
                    Err(error) => return Err(error),
                }
            }
        }
        unreachable!()
    }
    /// The largest force left over on the free degrees of freedom, the forces
    /// on a corner summed over the subdomains that share it.
    fn residual(&self, layout: &Layout, forces: &[Vector]) -> Scalar {
        let mut corners = Vector::zero(layout.corner_dofs.count());
        let mut largest = 0.0_f64;
        layout.splits.iter().zip(forces).for_each(|(split, force)| {
            split
                .dual()
                .iter()
                .for_each(|&dof| largest = largest.max(force[dof].abs()));
            split
                .primal()
                .iter()
                .zip(split.primal_global())
                .for_each(|(&dof, &global)| corners[global] += force[dof])
        });
        (0..corners.len()).fold(largest, |m, corner| m.max(corners[corner].abs()))
    }
    /// How far the copies of a node on the interface are from agreeing.
    fn jump(&self, layout: &Layout, states: &[Vec<[f64; 3]>]) -> Vector {
        layout.interfaces.iter().zip(states).fold(
            Vector::zero(layout.num_multipliers),
            |sum, (interface, state)| {
                let flat: Vector = state.iter().flatten().copied().collect();
                sum + interface.apply(&flat, layout.num_multipliers)
            },
        )
    }
}
