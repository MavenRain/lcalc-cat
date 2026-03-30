//! Project-wide error type.
//!
//! Every fallible operation in `lcalc-cat` returns [`Error`].  The enum
//! covers input validation, numerical convergence failures, and (when
//! the `wasm` feature is active) serialization boundaries.

/// All errors in lcalc-cat.
#[derive(Debug, Clone)]
pub enum Error {
    /// A dose value was not strictly positive.
    InvalidDose { value: f64 },
    /// A well count was zero.
    InvalidWellCount { value: u32 },
    /// The negative count exceeded the tested count.
    NegativeExceedsTested { negative: u32, tested: u32 },
    /// Fewer than two dilution rows were provided.
    InsufficientData { rows: usize },
    /// A confidence level was not in the open interval (0, 1).
    InvalidConfidenceLevel { value: f64 },
    /// A frequency value was not strictly positive.
    InvalidFrequency { value: f64 },
    /// A p-value was outside [0, 1].
    InvalidPValue { value: f64 },
    /// A chi-square value was negative.
    InvalidChiSquare { value: f64 },
    /// An iterative solver did not converge within the iteration budget.
    ConvergenceFailure { iterations: u32, last_value: f64 },
    /// Bisection could not bracket the root in the given interval.
    NoBracket { a: f64, b: f64 },
    /// A floating-point computation produced NaN or infinity.
    Numerical { context: String },
    /// JSON serialization or deserialization failed (WASM boundary).
    Serialization(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDose { value } => {
                write!(f, "invalid dose: {value} (must be > 0)")
            }
            Self::InvalidWellCount { value } => {
                write!(f, "invalid well count: {value} (must be > 0)")
            }
            Self::NegativeExceedsTested { negative, tested } => {
                write!(
                    f,
                    "negative count {negative} exceeds tested count {tested}"
                )
            }
            Self::InsufficientData { rows } => {
                write!(f, "insufficient data: {rows} rows (need at least 2)")
            }
            Self::InvalidConfidenceLevel { value } => {
                write!(
                    f,
                    "invalid confidence level: {value} (must be in (0, 1))"
                )
            }
            Self::InvalidFrequency { value } => {
                write!(f, "invalid frequency: {value} (must be > 0)")
            }
            Self::InvalidPValue { value } => {
                write!(f, "invalid p-value: {value} (must be in [0, 1])")
            }
            Self::InvalidChiSquare { value } => {
                write!(f, "invalid chi-square: {value} (must be >= 0)")
            }
            Self::ConvergenceFailure {
                iterations,
                last_value,
            } => {
                write!(
                    f,
                    "solver did not converge after {iterations} iterations (last value: {last_value})"
                )
            }
            Self::NoBracket { a, b } => {
                write!(f, "no bracket found in [{a}, {b}]")
            }
            Self::Numerical { context } => {
                write!(f, "numerical error: {context}")
            }
            Self::Serialization(msg) => {
                write!(f, "serialization error: {msg}")
            }
        }
    }
}

impl std::error::Error for Error {}

#[cfg(feature = "wasm")]
impl From<Error> for wasm_bindgen::JsValue {
    fn from(err: Error) -> Self {
        wasm_bindgen::JsValue::from_str(&err.to_string())
    }
}
