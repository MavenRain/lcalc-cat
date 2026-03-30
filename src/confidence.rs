//! Profile likelihood confidence intervals.
//!
//! The profile likelihood method finds the frequencies where the
//! log-likelihood ratio equals the chi-square critical value,
//! giving exact (not Wald-approximation) confidence intervals.

use crate::assay::Assay;
use crate::error::Error;
use crate::likelihood::{self, Frequency, LogLikelihood};
use crate::solve::{self, DEFAULT_MAX_ITERATIONS, DEFAULT_TOLERANCE};

// ---------------------------------------------------------------------------
// ConfidenceLevel
// ---------------------------------------------------------------------------

/// Confidence level for interval estimation.
///
/// Must be in the open interval (0, 1).  Typical values: 0.95 (95%),
/// 0.99 (99%).
///
/// # Examples
///
/// ```
/// use lcalc_cat::confidence::ConfidenceLevel;
///
/// let cl = ConfidenceLevel::new(0.95).unwrap();
/// assert!((cl.value() - 0.95).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ConfidenceLevel(f64);

impl ConfidenceLevel {
    /// Create a new [`ConfidenceLevel`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfidenceLevel`] if `value` is not in
    /// the open interval (0, 1).
    pub fn new(value: f64) -> Result<Self, Error> {
        if value > 0.0 && value < 1.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(Error::InvalidConfidenceLevel { value })
        }
    }

    /// The raw confidence level.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }

    /// The chi-square critical value for a two-sided interval.
    ///
    /// For a confidence level `c`, we need `chi2_inv(c, 1)`.
    /// Common values:
    /// - 0.90 -> 2.706
    /// - 0.95 -> 3.841
    /// - 0.99 -> 6.635
    ///
    /// We use the Wilson-Hilferty approximation for the chi-square
    /// quantile with 1 degree of freedom.
    #[must_use]
    pub fn chi_square_critical(self) -> f64 {
        // For 1 df, the chi-square quantile is (z_{(1+c)/2})^2
        // where z is the standard normal quantile.
        // We use the rational approximation for the normal quantile.
        let p = f64::midpoint(1.0, self.0);
        let z = normal_quantile(p);
        z * z
    }
}

impl std::fmt::Display for ConfidenceLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.1}%", self.0 * 100.0)
    }
}

// ---------------------------------------------------------------------------
// ConfidenceInterval
// ---------------------------------------------------------------------------

/// Profile likelihood confidence interval for the cell frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceInterval {
    lower: Frequency,
    upper: Frequency,
    level: ConfidenceLevel,
}

impl ConfidenceInterval {
    /// Lower bound of the confidence interval.
    #[must_use]
    pub fn lower(&self) -> Frequency {
        self.lower
    }

    /// Upper bound of the confidence interval.
    #[must_use]
    pub fn upper(&self) -> Frequency {
        self.upper
    }

    /// The confidence level.
    #[must_use]
    pub fn level(&self) -> ConfidenceLevel {
        self.level
    }
}

impl std::fmt::Display for ConfidenceInterval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}, {}] ({})", self.lower, self.upper, self.level)
    }
}

// ---------------------------------------------------------------------------
// Profile likelihood CI
// ---------------------------------------------------------------------------

/// Compute the profile likelihood confidence interval.
///
/// Finds frequencies `f_lo` and `f_hi` where
/// `2 * [ll_max - ll(f)] = chi2_critical(level, 1 df)`.
///
/// # Errors
///
/// Returns an error if bisection cannot bracket the roots.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
/// use lcalc_cat::likelihood::mle;
/// use lcalc_cat::confidence::{ConfidenceLevel, profile_ci};
///
/// let assay = Assay::new(vec![
///     DilutionRow::new(Dose::new(100.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(20).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(300.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(12).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(1000.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(2).unwrap()).unwrap(),
/// ]).unwrap();
///
/// let result = mle(&assay).unwrap();
/// let ci = profile_ci(&assay, result.frequency(), result.log_likelihood(), ConfidenceLevel::new(0.95).unwrap()).unwrap();
/// assert!(ci.lower().value() < result.frequency().value());
/// assert!(ci.upper().value() > result.frequency().value());
/// ```
pub fn profile_ci(
    assay: &Assay,
    freq: Frequency,
    max_ll: LogLikelihood,
    level: ConfidenceLevel,
) -> Result<ConfidenceInterval, Error> {
    let critical = level.chi_square_critical();
    let target_ll = max_ll.value() - critical / 2.0;

    // Profile likelihood function: f -> ll(f)
    let profile = |f_val: f64| -> Result<f64, Error> {
        let f = Frequency::new(f_val.max(f64::EPSILON))?;
        likelihood::log_likelihood(assay, f).map(likelihood::LogLikelihood::value)
    };

    // Lower bound: bisect in (epsilon, f_hat)
    #[allow(clippy::needless_borrows_for_generic_args)]
    let lower_result = solve::bisect(
        f64::EPSILON,
        freq.value(),
        &profile,
        target_ll,
        DEFAULT_TOLERANCE,
        DEFAULT_MAX_ITERATIONS,
    )?;
    let lower = Frequency::new(lower_result.value())?;

    // Upper bound: find a bracket first by doubling from f_hat
    let upper_bracket = find_upper_bracket(freq.value(), &profile, target_ll)?;
    #[allow(clippy::needless_borrows_for_generic_args)]
    let upper_result = solve::bisect(
        freq.value(),
        upper_bracket,
        &profile,
        target_ll,
        DEFAULT_TOLERANCE,
        DEFAULT_MAX_ITERATIONS,
    )?;
    let upper = Frequency::new(upper_result.value())?;

    Ok(ConfidenceInterval {
        lower,
        upper,
        level,
    })
}

/// Find an upper bracket for the profile likelihood CI.
///
/// Starting at `2 * f_hat`, double until `profile(x) < target`.
fn find_upper_bracket(
    f_hat: f64,
    profile: &impl Fn(f64) -> Result<f64, Error>,
    target_ll: f64,
) -> Result<f64, Error> {
    find_upper_bracket_recurse(f_hat * 2.0, profile, target_ll, 0)
}

fn find_upper_bracket_recurse(
    candidate: f64,
    profile: &impl Fn(f64) -> Result<f64, Error>,
    target_ll: f64,
    depth: u32,
) -> Result<f64, Error> {
    if depth > 50 {
        Err(Error::NoBracket {
            a: candidate / 2.0,
            b: candidate,
        })
    } else {
        let ll = profile(candidate)?;
        if ll < target_ll {
            Ok(candidate)
        } else {
            find_upper_bracket_recurse(candidate * 2.0, profile, target_ll, depth + 1)
        }
    }
}

// ---------------------------------------------------------------------------
// Normal quantile (rational approximation)
// ---------------------------------------------------------------------------

/// Approximate the standard normal quantile function.
///
/// Uses the rational approximation from Abramowitz & Stegun (26.2.23)
/// with refinement.  Accurate to ~4.5e-4, which is sufficient for
/// computing chi-square critical values.
fn normal_quantile(p: f64) -> f64 {
    // Abramowitz & Stegun 26.2.23
    // For p > 0.5, we compute for t = sqrt(-2 ln(1-p))
    let pp = if p > 0.5 { 1.0 - p } else { p };
    let t = (-2.0 * pp.ln()).sqrt();

    // Rational approximation coefficients
    let c0 = 2.515_517;
    let c1 = 0.802_853;
    let c2 = 0.010_328;
    let d1 = 1.432_788;
    let d2 = 0.189_269;
    let d3 = 0.001_308;

    let z = t - (c0 + c1 * t + c2 * t * t)
        / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t);

    if p > 0.5 { z } else { -z }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assay::{Assay, DilutionRow, Dose, NegativeCount, WellCount};
    use crate::likelihood::mle;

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
    fn confidence_level_rejects_zero() {
        assert!(ConfidenceLevel::new(0.0).is_err());
    }

    #[test]
    fn confidence_level_rejects_one() {
        assert!(ConfidenceLevel::new(1.0).is_err());
    }

    #[test]
    fn chi_square_critical_at_95() -> Result<(), Error> {
        let cl = ConfidenceLevel::new(0.95)?;
        let crit = cl.chi_square_critical();
        // Should be approximately 3.841
        assert!((crit - 3.841).abs() < 0.01);
        Ok(())
    }

    #[test]
    fn ci_brackets_mle() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let ci = profile_ci(
            &assay,
            result.frequency(),
            result.log_likelihood(),
            ConfidenceLevel::new(0.95)?,
        )?;
        assert!(ci.lower().value() < result.frequency().value());
        assert!(ci.upper().value() > result.frequency().value());
        Ok(())
    }

    #[test]
    fn wider_ci_at_99_percent() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let ci_95 = profile_ci(
            &assay,
            result.frequency(),
            result.log_likelihood(),
            ConfidenceLevel::new(0.95)?,
        )?;
        let ci_99 = profile_ci(
            &assay,
            result.frequency(),
            result.log_likelihood(),
            ConfidenceLevel::new(0.99)?,
        )?;
        let width_95 = ci_95.upper().value() - ci_95.lower().value();
        let width_99 = ci_99.upper().value() - ci_99.lower().value();
        assert!(width_99 > width_95);
        Ok(())
    }

    #[test]
    fn normal_quantile_at_975() {
        // z_{0.975} ≈ 1.96
        let z = normal_quantile(0.975);
        assert!((z - 1.96).abs() < 0.01);
    }
}
