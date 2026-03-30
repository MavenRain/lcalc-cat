//! WASM boundary layer.
//!
//! This module provides a [`wasm_bindgen`]-annotated entry point that
//! accepts JSON input and returns JSON output.  It is the only place
//! where `.run()` is called on the [`Io`](comp_cat_rs::effect::io::Io).

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::assay::{Assay, DilutionRow, Dose, NegativeCount, WellCount};
use crate::confidence::ConfidenceLevel;
use crate::error::Error;

// ---------------------------------------------------------------------------
// JSON input types
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct AnalysisInput {
    rows: Vec<RowInput>,
    confidence_level: Option<f64>,
}

#[derive(Deserialize)]
struct RowInput {
    dose: f64,
    tested: u32,
    negative: u32,
}

// ---------------------------------------------------------------------------
// JSON output types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct AnalysisOutput {
    frequency: f64,
    one_over_frequency: f64,
    log_likelihood: f64,
    lower_bound: f64,
    upper_bound: f64,
    confidence_level: f64,
    chi_square: f64,
    degrees_of_freedom: u32,
    p_value: f64,
    fit_quality: String,
    converged: bool,
}

// ---------------------------------------------------------------------------
// WASM entry point
// ---------------------------------------------------------------------------

/// Run a limiting dilution analysis from JSON input.
///
/// # Input format
///
/// ```json
/// {
///   "rows": [
///     { "dose": 100, "tested": 24, "negative": 20 },
///     { "dose": 300, "tested": 24, "negative": 12 },
///     { "dose": 1000, "tested": 24, "negative": 2 }
///   ],
///   "confidence_level": 0.95
/// }
/// ```
///
/// # Output format
///
/// ```json
/// {
///   "frequency": 0.00234,
///   "one_over_frequency": 427.35,
///   "log_likelihood": -42.1,
///   "lower_bound": 0.00180,
///   "upper_bound": 0.00305,
///   "confidence_level": 0.95,
///   "chi_square": 1.23,
///   "degrees_of_freedom": 2,
///   "p_value": 0.54,
///   "fit_quality": "good",
///   "converged": true
/// }
/// ```
#[wasm_bindgen]
pub fn analyze(input: &str) -> Result<String, JsValue> {
    let parsed: AnalysisInput =
        serde_json::from_str(input).map_err(|e| Error::Serialization(e.to_string()))?;

    let level = ConfidenceLevel::new(parsed.confidence_level.unwrap_or(0.95))?;

    let rows: Result<Vec<DilutionRow>, Error> = parsed
        .rows
        .iter()
        .map(|r| {
            Dose::new(r.dose).and_then(|dose| {
                WellCount::new(r.tested).and_then(|tested| {
                    NegativeCount::new(r.negative)
                        .and_then(|neg| DilutionRow::new(dose, tested, neg))
                })
            })
        })
        .collect();

    let assay = Assay::new(rows?)?;
    let result = crate::analyze(assay, level).run()?;

    let output = AnalysisOutput {
        frequency: result.frequency().value(),
        one_over_frequency: 1.0 / result.frequency().value(),
        log_likelihood: result.mle().log_likelihood().value(),
        lower_bound: result.confidence_interval().lower().value(),
        upper_bound: result.confidence_interval().upper().value(),
        confidence_level: level.value(),
        chi_square: result.goodness().chi_square().value(),
        degrees_of_freedom: result.goodness().degrees_of_freedom().value(),
        p_value: result.goodness().p_value().value(),
        fit_quality: result.goodness().fit_quality().to_string(),
        converged: result.mle().convergence()
            == crate::solve::ConvergenceStatus::Converged,
    };

    serde_json::to_string(&output).map_err(|e| Error::Serialization(e.to_string()).into())
}
