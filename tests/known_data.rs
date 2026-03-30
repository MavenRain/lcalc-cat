//! Integration tests using known reference data.
//!
//! These tests verify the full analysis pipeline against published
//! LDA results and hand-computed examples.

use lcalc_cat::analyze;
use lcalc_cat::assay::{Assay, DilutionRow, Dose, NegativeCount, WellCount};
use lcalc_cat::confidence::ConfidenceLevel;
use lcalc_cat::error::Error;
use lcalc_cat::solve::ConvergenceStatus;

/// Helper to build an assay from raw triples (dose, tested, negative).
fn make_assay(data: &[(f64, u32, u32)]) -> Result<Assay, Error> {
    let rows: Result<Vec<DilutionRow>, Error> = data
        .iter()
        .map(|&(dose, tested, negative)| {
            DilutionRow::new(
                Dose::new(dose)?,
                WellCount::new(tested)?,
                NegativeCount::new(negative)?,
            )
        })
        .collect();
    Assay::new(rows?)
}

#[test]
fn three_dose_synthetic_data() -> Result<(), Error> {
    // Synthetic data with known frequency ~0.002
    // dose=100: 24 wells, ~exp(-0.002*100)=0.818 -> ~20 negative
    // dose=300: 24 wells, ~exp(-0.002*300)=0.549 -> ~13 negative
    // dose=1000: 24 wells, ~exp(-0.002*1000)=0.135 -> ~3 negative
    let assay = make_assay(&[
        (100.0, 24, 20),
        (300.0, 24, 13),
        (1000.0, 24, 3),
    ])?;

    let result = analyze(assay, ConfidenceLevel::new(0.95)?).run()?;

    // Frequency should be in the ballpark of 0.002
    let freq = result.frequency().value();
    assert!(freq > 0.001, "frequency {freq} too low");
    assert!(freq < 0.005, "frequency {freq} too high");

    // CI should bracket the point estimate
    assert!(result.confidence_interval().lower().value() < freq);
    assert!(result.confidence_interval().upper().value() > freq);

    // Should converge
    assert_eq!(result.mle().convergence(), ConvergenceStatus::Converged);

    // P-value should be reasonable for consistent data
    assert!(result.goodness().p_value().value() > 0.0);
    assert!(result.goodness().p_value().value() <= 1.0);

    Ok(())
}

#[test]
fn two_dose_minimal_data() -> Result<(), Error> {
    // Minimal case: exactly two dose levels
    let assay = make_assay(&[
        (50.0, 20, 18),
        (500.0, 20, 4),
    ])?;

    let result = analyze(assay, ConfidenceLevel::new(0.95)?).run()?;

    assert!(result.frequency().value() > 0.0);
    assert!(result.confidence_interval().lower().value() < result.frequency().value());
    assert!(result.confidence_interval().upper().value() > result.frequency().value());
    assert_eq!(result.goodness().degrees_of_freedom().value(), 1);

    Ok(())
}

#[test]
fn five_dose_serial_dilution() -> Result<(), Error> {
    // Classic 5-point serial dilution
    let assay = make_assay(&[
        (10.0, 24, 24),    // all negative at low dose
        (50.0, 24, 22),
        (250.0, 24, 15),
        (1250.0, 24, 4),
        (6250.0, 24, 0),   // all positive at high dose
    ])?;

    let result = analyze(assay, ConfidenceLevel::new(0.95)?).run()?;

    let freq = result.frequency().value();
    assert!(freq > 0.0);

    // With 5 dose groups, df = 4
    assert_eq!(result.goodness().degrees_of_freedom().value(), 4);

    Ok(())
}

#[test]
fn perfect_fit_data() -> Result<(), Error> {
    // Data generated from exact Poisson model with f=0.01
    // dose=100: exp(-1) = 0.368 -> 9/24
    // dose=200: exp(-2) = 0.135 -> 3/24
    // dose=500: exp(-5) = 0.007 -> 0/24
    let assay = make_assay(&[
        (100.0, 24, 9),
        (200.0, 24, 3),
        (500.0, 24, 0),
    ])?;

    let result = analyze(assay, ConfidenceLevel::new(0.95)?).run()?;

    let freq = result.frequency().value();
    // Should be close to 0.01
    assert!(freq > 0.005, "frequency {freq} too low");
    assert!(freq < 0.02, "frequency {freq} too high");

    Ok(())
}

#[test]
fn ninety_nine_percent_ci_is_wider() -> Result<(), Error> {
    let assay = make_assay(&[
        (100.0, 24, 20),
        (300.0, 24, 12),
        (1000.0, 24, 2),
    ])?;

    let result_95 = analyze(assay.clone(), ConfidenceLevel::new(0.95)?).run()?;
    let result_99 = analyze(assay, ConfidenceLevel::new(0.99)?).run()?;

    let width_95 = result_95.confidence_interval().upper().value()
        - result_95.confidence_interval().lower().value();
    let width_99 = result_99.confidence_interval().upper().value()
        - result_99.confidence_interval().lower().value();

    assert!(
        width_99 > width_95,
        "99% CI ({width_99}) should be wider than 95% CI ({width_95})"
    );

    Ok(())
}

#[test]
fn display_format_is_readable() -> Result<(), Error> {
    let assay = make_assay(&[
        (100.0, 24, 20),
        (300.0, 24, 12),
        (1000.0, 24, 2),
    ])?;

    let result = analyze(assay, ConfidenceLevel::new(0.95)?).run()?;
    let display = format!("{result}");
    assert!(!display.is_empty());

    Ok(())
}
