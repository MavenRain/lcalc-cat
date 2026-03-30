//! Domain types for limiting dilution assay data.
//!
//! This module defines the core primitives that describe a dilution
//! experiment: [`Dose`], [`WellCount`], [`NegativeCount`], and their
//! composition into [`DilutionRow`] and [`Assay`].

use crate::error::Error;

// ---------------------------------------------------------------------------
// Dose
// ---------------------------------------------------------------------------

/// Number of cells per well at a given dilution level.
///
/// Must be strictly positive.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::Dose;
///
/// let d = Dose::new(100.0).unwrap();
/// assert!((d.value() - 100.0).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Dose(f64);

impl Dose {
    /// Create a new [`Dose`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDose`] if `value` is not strictly positive
    /// or is not finite.
    pub fn new(value: f64) -> Result<Self, Error> {
        if value > 0.0 && value.is_finite() {
            Ok(Self(value))
        } else {
            Err(Error::InvalidDose { value })
        }
    }

    /// The raw dose value.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for Dose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// WellCount
// ---------------------------------------------------------------------------

/// Total number of wells tested at a dilution level.
///
/// Must be at least 1.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::WellCount;
///
/// let w = WellCount::new(24).unwrap();
/// assert_eq!(w.value(), 24);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WellCount(u32);

impl WellCount {
    /// Create a new [`WellCount`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidWellCount`] if `value` is zero.
    pub fn new(value: u32) -> Result<Self, Error> {
        match value {
            0 => Err(Error::InvalidWellCount { value }),
            _ => Ok(Self(value)),
        }
    }

    /// The raw count.
    #[must_use]
    pub fn value(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for WellCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// NegativeCount
// ---------------------------------------------------------------------------

/// Number of wells with no response (negative wells) at a dilution level.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::NegativeCount;
///
/// let n = NegativeCount::new(18).unwrap();
/// assert_eq!(n.value(), 18);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NegativeCount(u32);

impl NegativeCount {
    /// Create a new [`NegativeCount`].
    ///
    /// # Errors
    ///
    /// This constructor cannot fail on its own; the constraint that
    /// `negative <= tested` is enforced at the [`DilutionRow`] level.
    pub fn new(value: u32) -> Result<Self, Error> {
        Ok(Self(value))
    }

    /// The raw count.
    #[must_use]
    pub fn value(self) -> u32 {
        self.0
    }
}

impl std::fmt::Display for NegativeCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// ---------------------------------------------------------------------------
// DilutionRow
// ---------------------------------------------------------------------------

/// A single row of dilution data: one dose level with its test results.
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::{Dose, WellCount, NegativeCount, DilutionRow};
///
/// let row = DilutionRow::new(
///     Dose::new(1000.0).unwrap(),
///     WellCount::new(24).unwrap(),
///     NegativeCount::new(5).unwrap(),
/// ).unwrap();
/// assert_eq!(row.positive_count(), 19);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DilutionRow {
    dose: Dose,
    tested: WellCount,
    negative: NegativeCount,
}

impl DilutionRow {
    /// Create a new [`DilutionRow`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NegativeExceedsTested`] if `negative > tested`.
    pub fn new(
        dose: Dose,
        tested: WellCount,
        negative: NegativeCount,
    ) -> Result<Self, Error> {
        if negative.value() > tested.value() {
            Err(Error::NegativeExceedsTested {
                negative: negative.value(),
                tested: tested.value(),
            })
        } else {
            Ok(Self {
                dose,
                tested,
                negative,
            })
        }
    }

    /// The cell dose for this row.
    #[must_use]
    pub fn dose(&self) -> Dose {
        self.dose
    }

    /// The total number of wells tested.
    #[must_use]
    pub fn tested(&self) -> WellCount {
        self.tested
    }

    /// The number of negative (non-responding) wells.
    #[must_use]
    pub fn negative(&self) -> NegativeCount {
        self.negative
    }

    /// The number of positive (responding) wells.
    #[must_use]
    pub fn positive_count(&self) -> u32 {
        self.tested.value() - self.negative.value()
    }
}

impl std::fmt::Display for DilutionRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "dose={}, tested={}, negative={}",
            self.dose, self.tested, self.negative
        )
    }
}

// ---------------------------------------------------------------------------
// Assay
// ---------------------------------------------------------------------------

/// Complete assay data: two or more dilution rows.
///
/// An [`Assay`] is the input to the limiting dilution analysis.
/// It requires at least two rows so that the single-hit model is
/// identifiable (one data point cannot determine both the frequency
/// and assess goodness-of-fit).
///
/// # Examples
///
/// ```
/// use lcalc_cat::assay::{Assay, Dose, WellCount, NegativeCount, DilutionRow};
///
/// let rows = vec![
///     DilutionRow::new(
///         Dose::new(100.0).unwrap(),
///         WellCount::new(24).unwrap(),
///         NegativeCount::new(20).unwrap(),
///     ).unwrap(),
///     DilutionRow::new(
///         Dose::new(1000.0).unwrap(),
///         WellCount::new(24).unwrap(),
///         NegativeCount::new(5).unwrap(),
///     ).unwrap(),
/// ];
/// let assay = Assay::new(rows).unwrap();
/// assert_eq!(assay.rows().len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Assay {
    rows: Vec<DilutionRow>,
}

impl Assay {
    /// Create a new [`Assay`] from a vector of dilution rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientData`] if fewer than two rows are
    /// provided.
    pub fn new(rows: Vec<DilutionRow>) -> Result<Self, Error> {
        if rows.len() < 2 {
            Err(Error::InsufficientData { rows: rows.len() })
        } else {
            Ok(Self { rows })
        }
    }

    /// The dilution rows.
    #[must_use]
    pub fn rows(&self) -> &[DilutionRow] {
        &self.rows
    }

    /// Total number of wells across all rows.
    #[must_use]
    pub fn total_tested(&self) -> u32 {
        self.rows.iter().map(|r| r.tested().value()).sum()
    }

    /// Total number of negative wells across all rows.
    #[must_use]
    pub fn total_negative(&self) -> u32 {
        self.rows.iter().map(|r| r.negative().value()).sum()
    }

    /// Mean dose across all rows (unweighted).
    #[must_use]
    pub fn mean_dose(&self) -> f64 {
        let sum: f64 = self.rows.iter().map(|r| r.dose().value()).sum();
        let count = u32::try_from(self.rows.len()).unwrap_or(u32::MAX);
        sum / f64::from(count)
    }
}

impl std::fmt::Display for Assay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Assay({} rows)", self.rows.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dose_rejects_zero() {
        assert!(Dose::new(0.0).is_err());
    }

    #[test]
    fn dose_rejects_negative() {
        assert!(Dose::new(-1.0).is_err());
    }

    #[test]
    fn dose_rejects_nan() {
        assert!(Dose::new(f64::NAN).is_err());
    }

    #[test]
    fn dose_rejects_infinity() {
        assert!(Dose::new(f64::INFINITY).is_err());
    }

    #[test]
    fn dose_accepts_positive() -> Result<(), Error> {
        let d = Dose::new(42.0)?;
        assert!((d.value() - 42.0).abs() < f64::EPSILON);
        Ok(())
    }

    #[test]
    fn well_count_rejects_zero() {
        assert!(WellCount::new(0).is_err());
    }

    #[test]
    fn well_count_accepts_positive() -> Result<(), Error> {
        let w = WellCount::new(24)?;
        assert_eq!(w.value(), 24);
        Ok(())
    }

    #[test]
    fn dilution_row_rejects_negative_exceeds_tested() -> Result<(), Error> {
        let result = DilutionRow::new(
            Dose::new(100.0)?,
            WellCount::new(10)?,
            NegativeCount::new(11)?,
        );
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn dilution_row_positive_count() -> Result<(), Error> {
        let row = DilutionRow::new(
            Dose::new(100.0)?,
            WellCount::new(24)?,
            NegativeCount::new(18)?,
        )?;
        assert_eq!(row.positive_count(), 6);
        Ok(())
    }

    #[test]
    fn assay_rejects_single_row() -> Result<(), Error> {
        let rows = vec![DilutionRow::new(
            Dose::new(100.0)?,
            WellCount::new(24)?,
            NegativeCount::new(20)?,
        )?];
        assert!(Assay::new(rows).is_err());
        Ok(())
    }

    #[test]
    fn assay_total_tested() -> Result<(), Error> {
        let assay = Assay::new(vec![
            DilutionRow::new(
                Dose::new(100.0)?,
                WellCount::new(24)?,
                NegativeCount::new(20)?,
            )?,
            DilutionRow::new(
                Dose::new(1000.0)?,
                WellCount::new(12)?,
                NegativeCount::new(3)?,
            )?,
        ])?;
        assert_eq!(assay.total_tested(), 36);
        assert_eq!(assay.total_negative(), 23);
        Ok(())
    }
}
