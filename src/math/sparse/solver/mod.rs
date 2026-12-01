#[cfg(test)]
mod test;

use super::{
    SparseError,
    factor::{CscLdl, CscLu},
    matrix::CscMatrix,
};
use crate::math::{Scalar, Vector};
use alloc::rc::Rc;
use core::cell::{RefCell, RefMut};

/// Where the solves of a [`SparseSolver`] are done, in place of its own factorizations, such as on
/// a device.
///
/// The source gives the value at each position of the pattern the solver was made from, and
/// duplicate positions are summed by the backend. It may be asked from several threads at once.
pub trait SparseBackend {
    /// Solves for the values a source gives and a right-hand side.
    fn solve(
        &mut self,
        source: &(dyn Fn(usize, usize) -> Scalar + Sync),
        b: &Vector,
    ) -> Result<Vector, SparseError>;
}

/// A sparse direct solver for repeated solves on a fixed sparsity pattern.
///
/// Cloning shares the cached factorization, whose pivot order and fill pattern
/// are reused across solves, and which is made at the first solve that needs it,
/// so that a solver whose solves are a backend's does not pay for it. Symmetric values use an LDLᵀ factorization,
/// falling back to LU for that solve alone when a pivot degrades, and
/// otherwise. Symmetry is a caller-supplied guarantee about the source values,
/// not detected at runtime — a source whose symmetry can vary between solves
/// (e.g. a tangent that is only symmetric near a particular configuration)
/// must be declared asymmetric.
///
/// With a [`SparseBackend`] the solves are the backend's, which the clones share as they share the
/// factorizations; the inertia of [`SparseSolver::solve_ldl`] and the test of
/// [`SparseSolver::is_minimum`] remain those of the factorizations here.
#[derive(Clone)]
pub struct SparseSolver {
    symmetric: bool,
    backend: Option<Rc<RefCell<dyn SparseBackend>>>,
    size: usize,
    pattern: Rc<Vec<(usize, usize)>>,
    matrix: RefCell<Option<CscMatrix>>,
    factors: Rc<RefCell<Factors>>,
}

#[derive(Default)]
struct Factors {
    built: bool,
    ldl: Option<CscLdl>,
    lu: Option<CscLu>,
}

impl Factors {
    fn build(&mut self, matrix: &CscMatrix, symmetric: bool) {
        if !self.built {
            self.built = true;
            self.ldl = if symmetric {
                matrix.ldl_symbolic().ok()
            } else {
                None
            };
            self.lu = if self.ldl.is_none() {
                matrix.lu_symbolic().ok()
            } else {
                None
            };
        }
    }
}

impl SparseSolver {
    pub fn from_pattern(num: usize, pattern: Vec<(usize, usize)>, symmetric: bool) -> Self {
        assert!(
            !pattern.is_empty() || num == 0,
            "Matrix must have at least one entry."
        );
        assert!(
            pattern.iter().all(|&(i, j)| i < num && j < num),
            "Position out of bounds."
        );
        Self {
            symmetric,
            backend: None,
            size: num,
            pattern: Rc::new(pattern),
            matrix: RefCell::new(None),
            factors: Rc::default(),
        }
    }
    fn matrix(&self) -> RefMut<'_, CscMatrix> {
        RefMut::map(self.matrix.borrow_mut(), |matrix| {
            matrix.get_or_insert_with(|| {
                CscMatrix::from_pattern(self.size, self.size, self.pattern.to_vec())
            })
        })
    }
    /// The same solver, doing its solves with a backend, which is made for the same pattern.
    pub fn with_backend(mut self, backend: impl SparseBackend + 'static) -> Self {
        self.backend = Some(Rc::new(RefCell::new(backend)));
        self
    }
    /// The number of unknowns.
    pub fn size(&self) -> usize {
        self.size
    }
    /// Whether the values were declared symmetric.
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }
    #[cfg(test)]
    fn factored(&self) -> bool {
        self.factors.borrow().built
    }
    #[cfg(test)]
    fn matrix_built(&self) -> bool {
        self.matrix.borrow().is_some()
    }
    /// The nonzero (row, column) positions this structure was built from.
    pub fn pattern(&self) -> &[(usize, usize)] {
        &self.pattern
    }
    #[cfg(feature = "gpu")]
    pub(crate) fn shared_pattern(&self) -> Rc<Vec<(usize, usize)>> {
        self.pattern.clone()
    }
    /// Solve using the LDLᵀ factorization alone, reporting its inertia and
    /// never substituting LU.
    ///
    /// A caller that gates on inertia — a trust region asking whether a shift
    /// has made the model admissible — needs this factorization's own verdict,
    /// which an LU rescue would quietly launder into an answer carrying no
    /// inertia at all. Errors instead: `Unsymmetric` if the solver was not
    /// built for symmetric values, or whatever the refactorization reports.
    pub fn solve_ldl(
        &self,
        source: impl FnMut(usize, usize) -> Scalar,
        b: &Vector,
    ) -> Result<(Vector, (usize, usize, usize)), SparseError> {
        let mut matrix = self.matrix();
        matrix.fill(source);
        let mut factors = self.factors.borrow_mut();
        factors.build(&matrix, self.symmetric);
        let cached = factors.ldl.as_mut().ok_or(SparseError::Unsymmetric)?;
        cached.refactor(&matrix)?;
        Ok((cached.solve(b), cached.inertia()))
    }
    /// Whether the matrix of a source, the Hessian bordered by the given number of
    /// independent constraints, is positive definite on the constraints' null space.
    ///
    /// `None` when the LDLᵀ factorization cannot say, being unavailable for an
    /// asymmetric solver or broken down at these values: unverified is not a minimum.
    pub fn is_minimum(
        &self,
        source: impl FnMut(usize, usize) -> Scalar,
        constraints: usize,
    ) -> Option<bool> {
        let mut matrix = self.matrix();
        matrix.fill(source);
        let mut factors = self.factors.borrow_mut();
        factors.build(&matrix, self.symmetric);
        let cached = factors.ldl.as_mut()?;
        cached.refactor(&matrix).ok()?;
        Some(cached.is_minimum(constraints))
    }
    /// Solve a system of linear equations with values from a source,
    /// refactoring the cached factorization when possible. A backend may ask
    /// the source from several threads at once.
    ///
    /// A symmetric solver uses its LDLᵀ factorization, solving by LU for any
    /// solve in which a pivot degrades; LU carries no inertia, so see
    /// [`SparseSolver::solve_ldl`] for a solve that reports it instead of
    /// falling back.
    pub fn solve(
        &self,
        source: impl Fn(usize, usize) -> Scalar + Sync,
        b: &Vector,
    ) -> Result<Vector, SparseError> {
        if let Some(backend) = &self.backend {
            return backend.borrow_mut().solve(&source, b);
        }
        let mut matrix = self.matrix();
        matrix.fill(source);
        let mut factors = self.factors.borrow_mut();
        factors.build(&matrix, self.symmetric);
        if let Some(cached) = factors.ldl.as_mut()
            && cached.refactor(&matrix).is_ok()
        {
            return Ok(cached.solve(b));
        }
        if let Some(cached) = factors.lu.as_mut()
            && cached.refactor(&matrix).is_ok()
        {
            return Ok(cached.solve(b));
        }
        let fresh = match matrix.lu_symbolic() {
            Ok(mut symbolic) => match symbolic.refactor(&matrix) {
                Ok(()) => symbolic,
                Err(_) => matrix.lu_amd()?,
            },
            Err(_) => matrix.lu_amd()?,
        };
        let solution = fresh.solve(b);
        factors.lu = Some(fresh);
        Ok(solution)
    }
}
