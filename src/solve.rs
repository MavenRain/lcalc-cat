//! Generic numerical solvers: Newton-Raphson and bisection.
//!
//! Both algorithms are implemented recursively (no loops, no mutation)
//! and parameterized by closures so they can be reused across the
//! likelihood and confidence modules.

use crate::error::Error;

/// Default convergence tolerance for iterative solvers.
pub const DEFAULT_TOLERANCE: f64 = 1e-10;

/// Default maximum iteration count.
pub const DEFAULT_MAX_ITERATIONS: u32 = 100;

// ---------------------------------------------------------------------------
// ConvergenceStatus
// ---------------------------------------------------------------------------

/// Outcome of an iterative solve.
///
/// [`Converged`](ConvergenceStatus::Converged) means the solver reached
/// the requested tolerance.  [`MaxIterations`](ConvergenceStatus::MaxIterations)
/// means it exhausted its budget but still produced its best estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergenceStatus {
    /// The solver converged within tolerance.
    Converged,
    /// The solver reached the iteration limit without converging.
    MaxIterations(u32),
}

impl std::fmt::Display for ConvergenceStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Converged => write!(f, "converged"),
            Self::MaxIterations(n) => write!(f, "max iterations ({n})"),
        }
    }
}

// ---------------------------------------------------------------------------
// SolveResult
// ---------------------------------------------------------------------------

/// The result of an iterative solve: the estimated root plus metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveResult {
    value: f64,
    iterations: u32,
    status: ConvergenceStatus,
}

impl SolveResult {
    /// The estimated root or optimum.
    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Number of iterations performed.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Whether the solver converged.
    #[must_use]
    pub fn status(&self) -> ConvergenceStatus {
        self.status
    }
}

impl std::fmt::Display for SolveResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "value={}, iterations={}, {}",
            self.value, self.iterations, self.status
        )
    }
}

// ---------------------------------------------------------------------------
// Newton-Raphson
// ---------------------------------------------------------------------------

/// Find the root of `f_prime(x) = 0` via Newton-Raphson iteration.
///
/// This is designed for maximizing a concave function: given the first
/// and second derivatives, the update rule is `x_{n+1} = x_n - f'(x_n) / f''(x_n)`.
///
/// # Errors
///
/// Returns [`Error::Numerical`] if the second derivative is zero at any step,
/// or if the computation produces NaN or infinity.
///
/// # Examples
///
/// ```
/// use lcalc_cat::solve::{newton_raphson, DEFAULT_TOLERANCE, DEFAULT_MAX_ITERATIONS};
///
/// // Maximize f(x) = -(x-3)^2, so f'(x) = -2(x-3), f''(x) = -2
/// let result = newton_raphson(
///     0.0,
///     |x| -2.0 * (x - 3.0),
///     |_| -2.0,
///     DEFAULT_TOLERANCE,
///     DEFAULT_MAX_ITERATIONS,
/// ).unwrap();
/// assert!((result.value() - 3.0).abs() < DEFAULT_TOLERANCE);
/// ```
pub fn newton_raphson(
    initial: f64,
    f_prime: impl Fn(f64) -> f64,
    f_double_prime: impl Fn(f64) -> f64,
    tolerance: f64,
    max_iterations: u32,
) -> Result<SolveResult, Error> {
    newton_step(initial, &f_prime, &f_double_prime, tolerance, max_iterations, 0)
}

fn newton_step(
    x: f64,
    f_prime: &impl Fn(f64) -> f64,
    f_double_prime: &impl Fn(f64) -> f64,
    tolerance: f64,
    max_iterations: u32,
    iteration: u32,
) -> Result<SolveResult, Error> {
    if iteration >= max_iterations {
        Ok(SolveResult {
            value: x,
            iterations: iteration,
            status: ConvergenceStatus::MaxIterations(max_iterations),
        })
    } else {
        let fp = f_prime(x);
        let fpp = f_double_prime(x);
        if !fpp.is_finite() || fpp.abs() < f64::EPSILON {
            Err(Error::Numerical {
                context: format!(
                    "second derivative is zero or non-finite at x={x}"
                ),
            })
        } else {
            let step = fp / fpp;
            let x_new = x - step;
            if !x_new.is_finite() {
                Err(Error::Numerical {
                    context: format!(
                        "Newton step produced non-finite value at iteration {iteration}"
                    ),
                })
            } else if step.abs() < tolerance {
                Ok(SolveResult {
                    value: x_new,
                    iterations: iteration + 1,
                    status: ConvergenceStatus::Converged,
                })
            } else {
                newton_step(
                    x_new,
                    f_prime,
                    f_double_prime,
                    tolerance,
                    max_iterations,
                    iteration + 1,
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Bisection
// ---------------------------------------------------------------------------

/// Find `x` in `[a, b]` where `f(x) = target` via bisection.
///
/// Requires `f(a) - target` and `f(b) - target` to have opposite signs
/// (i.e., the target is bracketed).
///
/// # Errors
///
/// Returns [`Error::NoBracket`] if the target is not bracketed.
/// Returns [`Error::Numerical`] if `f` returns an error at any step.
///
/// # Examples
///
/// ```
/// use lcalc_cat::solve::{bisect, DEFAULT_TOLERANCE, DEFAULT_MAX_ITERATIONS};
///
/// // Find where x^2 = 2, i.e. sqrt(2)
/// let result = bisect(
///     1.0,
///     2.0,
///     |x| Ok(x * x),
///     2.0,
///     DEFAULT_TOLERANCE,
///     DEFAULT_MAX_ITERATIONS,
/// ).unwrap();
/// assert!((result.value() - std::f64::consts::SQRT_2).abs() < DEFAULT_TOLERANCE);
/// ```
pub fn bisect(
    a: f64,
    b: f64,
    f: impl Fn(f64) -> Result<f64, Error>,
    target: f64,
    tolerance: f64,
    max_iterations: u32,
) -> Result<SolveResult, Error> {
    let fa = f(a)? - target;
    let fb = f(b)? - target;
    if fa * fb > 0.0 {
        Err(Error::NoBracket { a, b })
    } else {
        bisect_step(a, b, fa, &f, target, tolerance, max_iterations, 0)
    }
}

#[allow(clippy::too_many_arguments)]
fn bisect_step(
    lo: f64,
    hi: f64,
    f_lo: f64,
    func: &impl Fn(f64) -> Result<f64, Error>,
    target: f64,
    tolerance: f64,
    max_iterations: u32,
    iteration: u32,
) -> Result<SolveResult, Error> {
    let mid = f64::midpoint(lo, hi);
    if iteration >= max_iterations || (hi - lo).abs() < tolerance {
        let status = if (hi - lo).abs() < tolerance {
            ConvergenceStatus::Converged
        } else {
            ConvergenceStatus::MaxIterations(max_iterations)
        };
        Ok(SolveResult {
            value: mid,
            iterations: iteration,
            status,
        })
    } else {
        let f_mid = func(mid)? - target;
        if f_mid.abs() < f64::EPSILON {
            Ok(SolveResult {
                value: mid,
                iterations: iteration + 1,
                status: ConvergenceStatus::Converged,
            })
        } else if f_lo * f_mid < 0.0 {
            bisect_step(lo, mid, f_lo, func, target, tolerance, max_iterations, iteration + 1)
        } else {
            bisect_step(mid, hi, f_mid, func, target, tolerance, max_iterations, iteration + 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newton_finds_quadratic_maximum() -> Result<(), Error> {
        // f(x) = -(x-5)^2, maximum at x=5
        let result = newton_raphson(
            0.0,
            |x| -2.0 * (x - 5.0),
            |_| -2.0,
            DEFAULT_TOLERANCE,
            DEFAULT_MAX_ITERATIONS,
        )?;
        assert!((result.value() - 5.0).abs() < DEFAULT_TOLERANCE);
        assert_eq!(result.status(), ConvergenceStatus::Converged);
        Ok(())
    }

    #[test]
    fn newton_converges_quickly_for_quadratic() -> Result<(), Error> {
        // Quadratic: Newton-Raphson converges very quickly
        let result = newton_raphson(
            0.0,
            |x| -2.0 * (x - 3.0),
            |_| -2.0,
            DEFAULT_TOLERANCE,
            DEFAULT_MAX_ITERATIONS,
        )?;
        assert!(result.iterations() <= 2);
        Ok(())
    }

    #[test]
    fn bisect_finds_sqrt_2() -> Result<(), Error> {
        let result = bisect(
            1.0,
            2.0,
            |x| Ok(x * x),
            2.0,
            DEFAULT_TOLERANCE,
            DEFAULT_MAX_ITERATIONS,
        )?;
        assert!((result.value() - std::f64::consts::SQRT_2).abs() < DEFAULT_TOLERANCE);
        assert_eq!(result.status(), ConvergenceStatus::Converged);
        Ok(())
    }

    #[test]
    fn bisect_rejects_non_bracketed() {
        // x^2 is always positive in [1, 2], so target=0 is not bracketed
        let result = bisect(
            1.0,
            2.0,
            |x| Ok(x * x),
            -1.0,
            DEFAULT_TOLERANCE,
            DEFAULT_MAX_ITERATIONS,
        );
        assert!(result.is_err());
    }

    #[test]
    fn bisect_finds_exact_root() -> Result<(), Error> {
        // f(x) = x - 1, target = 0 => root at x = 1
        let result = bisect(
            0.0,
            2.0,
            |x| Ok(x),
            1.0,
            DEFAULT_TOLERANCE,
            DEFAULT_MAX_ITERATIONS,
        )?;
        assert!((result.value() - 1.0).abs() < DEFAULT_TOLERANCE);
        Ok(())
    }
}
