//! Log-likelihood function and maximum likelihood estimation.
//!
//! Under the single-hit Poisson model, the probability that a well is
//! negative at dose `d` with cell frequency `f` is `exp(-f * d)`.
//! This module computes the log-likelihood and its derivatives, then
//! finds the MLE via Newton-Raphson.

use crate::assay::Assay;
use crate::error::Error;
use crate::solve::{self, ConvergenceStatus, DEFAULT_MAX_ITERATIONS, DEFAULT_TOLERANCE};

// ---------------------------------------------------------------------------
// Frequency
// ---------------------------------------------------------------------------

/// Estimated frequency of the target cell type.
///
/// Must be strictly positive.
///
/// # Examples
///
/// ```
/// use lcalc_cat::likelihood::Frequency;
///
/// let f = Frequency::new(0.001).unwrap();
/// assert!((f.value() - 0.001).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Frequency(f64);

impl Frequency {
    /// Create a new [`Frequency`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidFrequency`] if `value` is not strictly
    /// positive or not finite.
    pub fn new(value: f64) -> Result<Self, Error> {
        if value > 0.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(Error::InvalidFrequency { value })
        }
    }

    /// The raw frequency value.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for Frequency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// LogLikelihood
// ---------------------------------------------------------------------------

/// Value of the log-likelihood function.
///
/// # Examples
///
/// ```
/// use lcalc_cat::likelihood::LogLikelihood;
///
/// let ll = LogLikelihood::new(-42.0);
/// assert!((ll.value() - (-42.0)).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct LogLikelihood(f64);

impl LogLikelihood {
    /// Create a new [`LogLikelihood`].  No validation is needed;
    /// log-likelihood can be any real number (typically negative).
    #[must_use]
    pub fn new(value: f64) -> Self {
        Self(value)
    }

    /// The raw log-likelihood value.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for LogLikelihood {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// MleResult
// ---------------------------------------------------------------------------

/// Result of maximum likelihood estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MleResult {
    frequency: Frequency,
    log_likelihood: LogLikelihood,
    convergence: ConvergenceStatus,
}

impl MleResult {
    /// The estimated frequency.
    #[must_use]
    pub fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// The log-likelihood at the MLE.
    #[must_use]
    pub fn log_likelihood(&self) -> LogLikelihood {
        self.log_likelihood
    }

    /// Convergence status of the solver.
    #[must_use]
    pub fn convergence(&self) -> ConvergenceStatus {
        self.convergence
    }
}

impl std::fmt::Display for MleResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "frequency={}, log_likelihood={}, {}",
            self.frequency, self.log_likelihood, self.convergence
        )
    }
}

// ---------------------------------------------------------------------------
// Log-likelihood and derivatives
// ---------------------------------------------------------------------------

/// Compute the log-likelihood for a given frequency.
///
/// `ll(f) = sum_i [ r_i * (-f * d_i) + (n_i - r_i) * ln(1 - exp(-f * d_i)) ]`
///
/// Uses `ln_1p(-exp(-f*d))` for numerical stability when `f*d` is small.
///
/// # Errors
///
/// Returns [`Error::Numerical`] if any term produces NaN.
pub fn log_likelihood(assay: &Assay, freq: Frequency) -> Result<LogLikelihood, Error> {
    let f = freq.value();
    assay
        .rows()
        .iter()
        .try_fold(0.0, |acc, row| {
            let d = row.dose().value();
            let n = f64::from(row.tested().value());
            let r = f64::from(row.negative().value());
            let fd = f * d;
            let neg_term = r * (-fd);
            // ln(1 - exp(-fd)) via ln_1p for stability
            let pos_term = (n - r) * (-fd).exp().neg_ln_1p_safe()?;
            let sum = acc + neg_term + pos_term;
            if sum.is_finite() {
                Ok(sum)
            } else {
                Err(Error::Numerical {
                    context: format!(
                        "log-likelihood produced non-finite value at dose={d}, freq={f}"
                    ),
                })
            }
        })
        .map(LogLikelihood::new)
}

/// First derivative of the log-likelihood with respect to frequency.
///
/// `ll'(f) = sum_i d_i * (n_i * p_i - r_i) / (1 - p_i)`
/// where `p_i = exp(-f * d_i)`.
#[must_use]
pub fn log_likelihood_prime(assay: &Assay, freq: f64) -> f64 {
    assay.rows().iter().fold(0.0, |acc, row| {
        let dose = row.dose().value();
        let tested = f64::from(row.tested().value());
        let neg = f64::from(row.negative().value());
        let prob_neg = (-freq * dose).exp();
        let prob_pos = 1.0 - prob_neg;
        // Guard against prob_pos = 0 (when freq * dose is very small)
        if prob_pos.abs() < f64::EPSILON {
            acc
        } else {
            acc + dose * (tested * prob_neg - neg) / prob_pos
        }
    })
}

/// Second derivative of the log-likelihood with respect to frequency.
///
/// `ll''(f) = - sum_i d_i^2 * n_i * exp(-f*d_i) / (1 - exp(-f*d_i))^2`
///
/// This is always negative (the log-likelihood is strictly concave),
/// which guarantees Newton-Raphson convergence.
#[must_use]
pub fn log_likelihood_double_prime(assay: &Assay, freq: f64) -> f64 {
    assay.rows().iter().fold(0.0, |acc, row| {
        let dose = row.dose().value();
        let tested = f64::from(row.tested().value());
        let prob_neg = (-freq * dose).exp();
        let prob_pos = 1.0 - prob_neg;
        if prob_pos.abs() < f64::EPSILON {
            acc
        } else {
            acc - dose * dose * tested * prob_neg / (prob_pos * prob_pos)
        }
    })
}

// ---------------------------------------------------------------------------
// MLE
// ---------------------------------------------------------------------------

/// Compute the maximum likelihood estimate of the cell frequency.
///
/// Uses a method-of-moments initial guess followed by Newton-Raphson.
///
/// # Errors
///
/// Returns [`Error::Numerical`] if the initial guess cannot be computed
/// (e.g., all wells are negative or all are positive).
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
/// use lcalc_cat::likelihood::mle;
///
/// let assay = Assay::new(vec![
///     DilutionRow::new(Dose::new(100.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(20).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(300.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(12).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(1000.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(2).unwrap()).unwrap(),
/// ]).unwrap();
///
/// let result = mle(&assay).unwrap();
/// assert!(result.frequency().value() > 0.0);
/// ```
pub fn mle(assay: &Assay) -> Result<MleResult, Error> {
    let initial = initial_guess(assay)?;
    let solve_result = solve::newton_raphson(
        initial,
        |f| log_likelihood_prime(assay, f),
        |f| log_likelihood_double_prime(assay, f),
        DEFAULT_TOLERANCE,
        DEFAULT_MAX_ITERATIONS,
    )?;
    let freq = Frequency::new(solve_result.value().max(f64::EPSILON))?;
    let ll = log_likelihood(assay, freq)?;
    Ok(MleResult {
        frequency: freq,
        log_likelihood: ll,
        convergence: solve_result.status(),
    })
}

/// Method-of-moments initial guess for the frequency.
///
/// `f_0 = -ln(total_negative / total_tested) / mean_dose`
fn initial_guess(assay: &Assay) -> Result<f64, Error> {
    let total_n = f64::from(assay.total_tested());
    let total_r = f64::from(assay.total_negative());
    let fraction = total_r / total_n;
    // If all wells are negative (fraction = 1) or all positive (fraction = 0),
    // we cannot compute a valid initial guess.
    if fraction <= 0.0 || fraction >= 1.0 {
        Err(Error::Numerical {
            context: String::from(
                "cannot compute initial guess: all wells are positive or all are negative",
            ),
        })
    } else {
        let mean_d = assay.mean_dose();
        Ok(-fraction.ln() / mean_d)
    }
}

// ---------------------------------------------------------------------------
// Helper trait for numerical stability
// ---------------------------------------------------------------------------

/// Extension trait for stable computation of `ln(1 - exp(-x))`.
trait NegLn1pSafe {
    /// Compute `ln(1 - self)` safely, where `self = exp(-fd)`.
    fn neg_ln_1p_safe(self) -> Result<f64, Error>;
}

impl NegLn1pSafe for f64 {
    fn neg_ln_1p_safe(self) -> Result<f64, Error> {
        // self = exp(-fd), so 0 < self <= 1
        // We want ln(1 - self)
        if self >= 1.0 {
            // 1 - self <= 0, log is undefined or -inf
            // This happens when fd ≈ 0, meaning dose * freq is tiny
            Err(Error::Numerical {
                context: String::from("ln(1 - exp(-fd)) undefined when fd is zero"),
            })
        } else {
            // Use ln_1p(-self) = ln(1 - self) for stability
            Ok((-self).ln_1p())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assay::{DilutionRow, Dose, NegativeCount, WellCount};

    fn sample_assay() -> Result<Assay, Error> {
        Assay::new(vec![
            DilutionRow::new(
                Dose::new(100.0)?,
                WellCount::new(24)?,
                NegativeCount::new(20)?,
            )?,
            DilutionRow::new(
                Dose::new(300.0)?,
                WellCount::new(24)?,
                NegativeCount::new(12)?,
            )?,
            DilutionRow::new(
                Dose::new(1000.0)?,
                WellCount::new(24)?,
                NegativeCount::new(2)?,
            )?,
        ])
    }

    #[test]
    fn mle_produces_positive_frequency() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        assert!(result.frequency().value() > 0.0);
        Ok(())
    }

    #[test]
    fn mle_converges() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        assert_eq!(result.convergence(), ConvergenceStatus::Converged);
        Ok(())
    }

    #[test]
    fn log_likelihood_at_mle_is_maximum() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let ll_at_mle = result.log_likelihood().value();
        // Check that nearby values have lower log-likelihood
        let freq_low = Frequency::new(result.frequency().value() * 0.9)?;
        let freq_high = Frequency::new(result.frequency().value() * 1.1)?;
        let ll_low = log_likelihood(&assay, freq_low)?.value();
        let ll_high = log_likelihood(&assay, freq_high)?.value();
        assert!(ll_at_mle >= ll_low);
        assert!(ll_at_mle >= ll_high);
        Ok(())
    }

    #[test]
    fn derivative_is_zero_at_mle() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let fp = log_likelihood_prime(&assay, result.frequency().value());
        assert!(fp.abs() < 1e-3, "derivative at MLE should be near zero, got {fp}");
        Ok(())
    }

    #[test]
    fn second_derivative_is_negative() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let fpp = log_likelihood_double_prime(&assay, result.frequency().value());
        assert!(fpp < 0.0);
        Ok(())
    }

    #[test]
    fn initial_guess_is_positive() -> Result<(), Error> {
        let assay = sample_assay()?;
        let guess = initial_guess(&assay)?;
        assert!(guess > 0.0);
        Ok(())
    }
}
