//! Chi-square goodness-of-fit test for the single-hit Poisson model.
//!
//! Compares observed negative/positive counts against the expected
//! counts under the estimated frequency, producing a chi-square
//! statistic, degrees of freedom, p-value, and qualitative fit
//! assessment.

use crate::assay::Assay;
use crate::error::Error;
use crate::gamma;
use crate::likelihood::Frequency;

// ---------------------------------------------------------------------------
// ChiSquare
// ---------------------------------------------------------------------------

/// Chi-square test statistic value.
///
/// Must be non-negative.
///
/// # Examples
///
/// ```
/// use lcalc_cat::goodness::ChiSquare;
///
/// let cs = ChiSquare::new(3.841).unwrap();
/// assert!((cs.value() - 3.841).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ChiSquare(f64);

impl ChiSquare {
    /// Create a new [`ChiSquare`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidChiSquare`] if `value` is negative.
    pub fn new(value: f64) -> Result<Self, Error> {
        if value >= 0.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(Error::InvalidChiSquare { value })
        }
    }

    /// The raw chi-square value.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for ChiSquare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// PValue
// ---------------------------------------------------------------------------

/// Statistical p-value in [0, 1].
///
/// # Examples
///
/// ```
/// use lcalc_cat::goodness::PValue;
///
/// let p = PValue::new(0.05).unwrap();
/// assert!((p.value() - 0.05).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PValue(f64);

impl PValue {
    /// Create a new [`PValue`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPValue`] if `value` is outside [0, 1].
    pub fn new(value: f64) -> Result<Self, Error> {
        if (0.0..=1.0).contains(&value) && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(Error::InvalidPValue { value })
        }
    }

    /// The raw p-value.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for PValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// DegreesOfFreedom
// ---------------------------------------------------------------------------

/// Degrees of freedom for the chi-square test.
///
/// For LDA with `k` dose groups and 1 estimated parameter, `df = k - 1`.
///
/// # Examples
///
/// ```
/// use lcalc_cat::goodness::DegreesOfFreedom;
///
/// let df = DegreesOfFreedom::new(2);
/// assert_eq!(df.value(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DegreesOfFreedom(u32);

impl DegreesOfFreedom {
    /// Create a new [`DegreesOfFreedom`].
    #[must_use]
    pub fn new(value: u32) -> Self {
        Self(value)
    }

    /// The raw degrees of freedom.
    #[must_use]
    pub fn value(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for DegreesOfFreedom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// FitQuality
// ---------------------------------------------------------------------------

/// Qualitative assessment of the single-hit model fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitQuality {
    /// p-value >= 0.05: data consistent with single-hit model.
    Good,
    /// 0.01 <= p-value < 0.05: marginal fit.
    Marginal,
    /// p-value < 0.01: poor fit, single-hit model may be inappropriate.
    Poor,
}

impl std::fmt::Display for FitQuality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Good => write!(f, "good"),
            Self::Marginal => write!(f, "marginal"),
            Self::Poor => write!(f, "poor"),
        }
    }
}

/// Assess fit quality from a p-value.
///
/// # Examples
///
/// ```
/// use lcalc_cat::goodness::{PValue, FitQuality, assess_fit};
///
/// let p = PValue::new(0.12).unwrap();
/// assert_eq!(assess_fit(p), FitQuality::Good);
/// ```
#[must_use]
pub fn assess_fit(p_value: PValue) -> FitQuality {
    if p_value.value() >= 0.05 {
        FitQuality::Good
    } else if p_value.value() >= 0.01 {
        FitQuality::Marginal
    } else {
        FitQuality::Poor
    }
}

// ---------------------------------------------------------------------------
// GoodnessResult
// ---------------------------------------------------------------------------

/// Result of the chi-square goodness-of-fit test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoodnessResult {
    chi_square: ChiSquare,
    degrees_of_freedom: DegreesOfFreedom,
    p_value: PValue,
    fit_quality: FitQuality,
}

impl GoodnessResult {
    /// The chi-square test statistic.
    #[must_use]
    pub fn chi_square(&self) -> ChiSquare {
        self.chi_square
    }

    /// Degrees of freedom.
    #[must_use]
    pub fn degrees_of_freedom(&self) -> DegreesOfFreedom {
        self.degrees_of_freedom
    }

    /// The p-value.
    #[must_use]
    pub fn p_value(&self) -> PValue {
        self.p_value
    }

    /// Qualitative fit assessment.
    #[must_use]
    pub fn fit_quality(&self) -> FitQuality {
        self.fit_quality
    }
}

impl std::fmt::Display for GoodnessResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "chi_square={}, df={}, p={}, fit={}",
            self.chi_square, self.degrees_of_freedom, self.p_value, self.fit_quality
        )
    }
}

// ---------------------------------------------------------------------------
// Chi-square test
// ---------------------------------------------------------------------------

/// Perform the chi-square goodness-of-fit test.
///
/// For each dose group, computes expected negative and positive counts
/// under the Poisson model at the given frequency, then accumulates
/// the Pearson chi-square statistic.
///
/// Degrees of freedom = (number of groups) - 1 (one parameter estimated).
///
/// # Errors
///
/// Returns [`Error::Numerical`] if expected counts are zero (degenerate data)
/// or the gamma function fails.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
/// use lcalc_cat::likelihood::{mle, Frequency};
/// use lcalc_cat::goodness::chi_square_test;
///
/// let assay = Assay::new(vec![
///     DilutionRow::new(Dose::new(100.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(20).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(300.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(12).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(1000.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(2).unwrap()).unwrap(),
/// ]).unwrap();
///
/// let mle_result = mle(&assay).unwrap();
/// let result = chi_square_test(&assay, mle_result.frequency()).unwrap();
/// assert!(result.p_value().value() >= 0.0);
/// assert!(result.p_value().value() <= 1.0);
/// ```
pub fn chi_square_test(assay: &Assay, freq: Frequency) -> Result<GoodnessResult, Error> {
    let freq_val = freq.value();
    let chi_sq_value = assay.rows().iter().try_fold(0.0, |acc, row| {
        let dose = row.dose().value();
        let tested = f64::from(row.tested().value());
        let neg = f64::from(row.negative().value());
        let prob_neg = (-freq_val * dose).exp();
        let expected_neg = tested * prob_neg;
        let expected_pos = tested * (1.0 - prob_neg);
        // Guard against zero expected counts
        if expected_neg < f64::EPSILON || expected_pos < f64::EPSILON {
            Err(Error::Numerical {
                context: format!(
                    "expected count is zero at dose={dose} (model is degenerate)"
                ),
            })
        } else {
            let observed_pos = tested - neg;
            let chi_neg = (neg - expected_neg).powi(2) / expected_neg;
            let chi_pos = (observed_pos - expected_pos).powi(2) / expected_pos;
            Ok(acc + chi_neg + chi_pos)
        }
    })?;

    let chi_square = ChiSquare::new(chi_sq_value)?;

    // df = k - 1 where k is the number of dose groups
    let k = u32::try_from(assay.rows().len()).map_err(|_| Error::Numerical {
        context: String::from("too many rows to fit in u32"),
    })?;
    let df = DegreesOfFreedom::new(k - 1);

    // p-value = 1 - CDF of chi-square distribution
    // chi-square CDF with df degrees of freedom = P(df/2, x/2)
    let p_val = 1.0 - gamma::gamma_p(f64::from(df.value()) / 2.0, chi_sq_value / 2.0)?;
    let p_value = PValue::new(p_val.clamp(0.0, 1.0))?;
    let fit_quality = assess_fit(p_value);

    Ok(GoodnessResult {
        chi_square,
        degrees_of_freedom: df,
        p_value,
        fit_quality,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assay::{DilutionRow, Dose, NegativeCount, WellCount};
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
    fn chi_square_is_non_negative() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let gof = chi_square_test(&assay, result.frequency())?;
        assert!(gof.chi_square().value() >= 0.0);
        Ok(())
    }

    #[test]
    fn p_value_in_unit_interval() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let gof = chi_square_test(&assay, result.frequency())?;
        assert!(gof.p_value().value() >= 0.0);
        assert!(gof.p_value().value() <= 1.0);
        Ok(())
    }

    #[test]
    fn degrees_of_freedom_is_k_minus_1() -> Result<(), Error> {
        let assay = sample_assay()?;
        let result = mle(&assay)?;
        let gof = chi_square_test(&assay, result.frequency())?;
        assert_eq!(gof.degrees_of_freedom().value(), 2); // 3 groups - 1
        Ok(())
    }

    #[test]
    fn assess_fit_boundaries() -> Result<(), Error> {
        assert_eq!(assess_fit(PValue::new(0.10)?), FitQuality::Good);
        assert_eq!(assess_fit(PValue::new(0.05)?), FitQuality::Good);
        assert_eq!(assess_fit(PValue::new(0.03)?), FitQuality::Marginal);
        assert_eq!(assess_fit(PValue::new(0.01)?), FitQuality::Marginal);
        assert_eq!(assess_fit(PValue::new(0.005)?), FitQuality::Poor);
        Ok(())
    }
}
