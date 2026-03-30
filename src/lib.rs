//! # lcalc-cat
//!
//! Limiting dilution analysis (LDA) with maximum likelihood estimation,
//! built on [`comp_cat_rs`].
//!
//! This crate is a functional, type-driven replacement for STEMCELL
//! Technologies' L-Calc software.  It estimates the frequency of a
//! target cell type from serial dilution data using the single-hit
//! Poisson model, computes profile likelihood confidence intervals,
//! and performs a chi-square goodness-of-fit test.
//!
//! ## Quick start
//!
//! ```
//! use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
//! use lcalc_cat::confidence::ConfidenceLevel;
//! use lcalc_cat::analyze;
//!
//! let assay = Assay::new(vec![
//!     DilutionRow::new(Dose::new(100.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(20).unwrap()).unwrap(),
//!     DilutionRow::new(Dose::new(300.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(12).unwrap()).unwrap(),
//!     DilutionRow::new(Dose::new(1000.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(2).unwrap()).unwrap(),
//! ]).unwrap();
//!
//! let result = analyze(assay, ConfidenceLevel::new(0.95).unwrap()).run().unwrap();
//! assert!(result.frequency().value() > 0.0);
//! ```

pub mod assay;
pub mod confidence;
pub mod error;
pub mod gamma;
pub mod goodness;
pub mod likelihood;
pub mod solve;
#[cfg(feature = "wasm")]
pub mod wasm;

use comp_cat_rs::effect::io::Io;

use crate::confidence::{ConfidenceInterval, ConfidenceLevel};
use crate::error::Error;
use crate::goodness::GoodnessResult;
use crate::likelihood::MleResult;

// ---------------------------------------------------------------------------
// AnalysisResult
// ---------------------------------------------------------------------------

/// Complete result of a limiting dilution analysis.
///
/// Bundles the MLE, confidence interval, and goodness-of-fit test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalysisResult {
    mle: MleResult,
    confidence_interval: ConfidenceInterval,
    goodness: GoodnessResult,
}

impl AnalysisResult {
    /// The MLE result (frequency, log-likelihood, convergence).
    #[must_use]
    pub fn mle(&self) -> &MleResult {
        &self.mle
    }

    /// Shorthand for the estimated frequency.
    #[must_use]
    pub fn frequency(&self) -> likelihood::Frequency {
        self.mle.frequency()
    }

    /// The profile likelihood confidence interval.
    #[must_use]
    pub fn confidence_interval(&self) -> &ConfidenceInterval {
        &self.confidence_interval
    }

    /// The chi-square goodness-of-fit result.
    #[must_use]
    pub fn goodness(&self) -> &GoodnessResult {
        &self.goodness
    }
}

impl std::fmt::Display for AnalysisResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "frequency={}, CI={}, {}",
            self.mle.frequency(),
            self.confidence_interval,
            self.goodness
        )
    }
}

// ---------------------------------------------------------------------------
// Top-level analysis
// ---------------------------------------------------------------------------

/// Run a complete limiting dilution analysis.
///
/// This is the main entry point.  It computes the MLE, profile
/// likelihood confidence interval, and chi-square goodness-of-fit
/// test, returning everything in an [`AnalysisResult`] wrapped in
/// [`Io`] for composability.
///
/// Call `.run()` at the boundary to execute.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
/// use lcalc_cat::confidence::ConfidenceLevel;
/// use lcalc_cat::analyze;
///
/// let assay = Assay::new(vec![
///     DilutionRow::new(Dose::new(100.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(20).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(300.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(12).unwrap()).unwrap(),
///     DilutionRow::new(Dose::new(1000.0).unwrap(), WellCount::new(24).unwrap(), NegativeCount::new(2).unwrap()).unwrap(),
/// ]).unwrap();
///
/// let result = analyze(assay, ConfidenceLevel::new(0.95).unwrap()).run().unwrap();
/// assert!(result.frequency().value() > 0.0);
/// assert!(result.confidence_interval().lower().value() < result.frequency().value());
/// assert!(result.confidence_interval().upper().value() > result.frequency().value());
/// ```
#[must_use]
pub fn analyze(assay: assay::Assay, level: ConfidenceLevel) -> Io<Error, AnalysisResult> {
    Io::suspend(move || {
        let mle = likelihood::mle(&assay)?;
        let ci = confidence::profile_ci(
            &assay,
            mle.frequency(),
            mle.log_likelihood(),
            level,
        )?;
        let gof = goodness::chi_square_test(&assay, mle.frequency())?;
        Ok(AnalysisResult {
            mle,
            confidence_interval: ci,
            goodness: gof,
        })
    })
}
